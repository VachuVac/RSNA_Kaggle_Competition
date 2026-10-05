"""The local LLM that reads Reports for Derived Labels: its weights and its vLLM engine.

Owns fetching an open-weights model once from the Hugging Face Hub into `weights/llm/` and the
record that pins it (repo id, the resolved commit, a sha256 per file and one hash over them), so a
Derived Label version is reproducible from commit + config + weights; checking a weights
directory against its record; and opening the model in vLLM with greedy, JSON-constrained
answers. Runs in the `label` service (`env/docker/label.Dockerfile`), the only image with vLLM;
`huggingface_hub` and `vllm` are imported inside the functions that need them. Reports never
leave this machine (spec story 1): the Hub is contacted only to download weights.
"""

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_LLM_SUBDIR = "llm"
# huggingface_hub's bookkeeping inside a local_dir download; not part of the weights.
_HUB_METADATA = ".cache"
_CHUNK = 16 * 2**20


def llm_dir(weights_dir: Path, repo_id: str) -> Path:
    """Directory holding the weights of Hub model `repo_id` (`org/name` → `llm/org__name`)."""
    return weights_dir / _LLM_SUBDIR / repo_id.replace("/", "__")


def _record_path(weights_dir: Path, repo_id: str) -> Path:
    path = llm_dir(weights_dir, repo_id)
    return path.with_name(path.name + ".json")


def fetch_llm(
    repo_id: str,
    weights_dir: Path,
    *,
    revision: str = "main",
    resolve: Callable[[str, str], str] | None = None,
    download: Callable[[str, str, Path], None] | None = None,
) -> dict:
    """Download Hub model `repo_id` at `revision` into `llm_dir` once; returns its record.

    `revision` (a branch, tag or commit) is resolved to a commit first, and that commit is
    downloaded, so the record names exactly what is on disk. The record is the JSON file beside
    the directory, written last: an existing record means the fetch is complete and nothing is
    downloaded; a directory without one is an interrupted fetch, and the download resumes into
    it. Record keys: `repo_id`, `requested_revision`, `revision` (the commit), `files`
    (relative path → sha256), `bytes`, `hash` (sha256 over the sorted `files` lines).

    `resolve(repo_id, revision) -> commit` and `download(repo_id, commit, dest)` default to the
    Hugging Face Hub (needs the internet), downloading the repo's top-level files only (what
    vLLM loads); tests pass fakes.
    """
    record_path = _record_path(weights_dir, repo_id)
    if record_path.is_file():
        return read_llm_record(weights_dir, repo_id)
    commit = (resolve or _hub_commit)(repo_id, revision)
    dest = llm_dir(weights_dir, repo_id)
    (download or _hub_download)(repo_id, commit, dest)
    files = _hash_files(dest)
    record = {
        "repo_id": repo_id,
        "requested_revision": revision,
        "revision": commit,
        "files": files,
        "bytes": sum((dest / rel).stat().st_size for rel in files),
        "hash": _combined_hash(files),
    }
    tmp = record_path.with_name(record_path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, record_path)
    return record


def read_llm_record(weights_dir: Path, repo_id: str) -> dict:
    """The record `fetch_llm` wrote for `repo_id`.

    Raises:
        FileNotFoundError: no complete fetch of `repo_id` under `weights_dir`.
    """
    path = _record_path(weights_dir, repo_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"no record of {repo_id} at {path}; run scripts/fetch_llm.py --model {repo_id}"
        )
    return json.loads(path.read_text(encoding="utf8"))


def verify_llm(weights_dir: Path, repo_id: str) -> dict:
    """Rehash `repo_id`'s weights and return its record if every file still matches it.

    Reads every byte (tens of GB for a 32B model). Raises `ValueError` naming each changed,
    missing or extra file, and `FileNotFoundError` as `read_llm_record`.
    """
    record = read_llm_record(weights_dir, repo_id)
    actual = _hash_files(llm_dir(weights_dir, repo_id))
    expected = record["files"]
    problems = [f"changed: {rel}" for rel in expected if rel in actual and actual[rel] != expected[rel]]
    problems += [f"missing: {rel}" for rel in expected if rel not in actual]
    problems += [f"extra: {rel}" for rel in actual if rel not in expected]
    if problems:
        raise ValueError(f"{repo_id} differs from its record: " + "; ".join(sorted(problems)))
    return record


@dataclass(frozen=True)
class Answer:
    """One conversation's answer and its token counts.

    `json` is the final JSON object, or "" when there is none; `raw` is all generated text,
    reasoning included.
    """

    json: str
    raw: str
    prompt_tokens: int
    output_tokens: int


# Per model family (config.json's model_type): how to keep the answer short and where the JSON
# constraint starts. Qwen3's thinking is switched off; gpt-oss always reasons, so its effort is low
# and the reasoning parser holds the JSON grammar back until the final channel.
_FAMILIES = {
    "qwen3": {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_parser": ""},
    "gpt_oss": {"chat_template_kwargs": {"reasoning_effort": "low"}, "reasoning_parser": "openai_gptoss"},
}


class LlmEngine:
    """A model opened in vLLM by `open_llm`; `record` is its weights record."""

    def __init__(self, llm: object, record: dict, family: str) -> None:
        self._llm = llm
        self.record = record
        self.family = family

    def answer(
        self, conversations: list[list[dict[str, str]]], schema: dict, max_tokens: int
    ) -> list[Answer]:
        """Greedy answers to chat `conversations` (lists of `{"role", "content"}`), in order.

        The answer is constrained to the JSON Schema `schema` (after any reasoning); generation
        stops at `max_tokens`, so a cut-off answer comes back with `json == ""`.
        """
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        params = SamplingParams(
            temperature=0.0, max_tokens=max_tokens, structured_outputs=StructuredOutputsParams(json=schema)
        )
        outputs = self._llm.chat(
            conversations,
            params,
            use_tqdm=False,
            chat_template_kwargs=_FAMILIES[self.family]["chat_template_kwargs"],
        )
        answers = []
        for out in outputs:
            completion = out.outputs[0]
            text, n_prompt, n_answer = completion.text, len(out.prompt_token_ids), len(completion.token_ids)
            answers.append(Answer(final_json(text), text, n_prompt, n_answer))
        return answers


def open_llm(
    weights_dir: Path,
    repo_id: str,
    *,
    max_model_len: int = 6144,
    gpu_memory_utilization: float = 0.92,
) -> LlmEngine:
    """Load fetched model `repo_id` into vLLM on the first visible GPU; returns its engine.

    `max_model_len` is in tokens (prompt + answer). Takes minutes and most of the GPU's memory
    (`gpu_memory_utilization` is the share vLLM may claim). Loads only from `llm_dir`; nothing
    is downloaded. Raises `FileNotFoundError` as `read_llm_record` and `ValueError` for a model
    family without settings here.
    """
    from vllm import LLM

    record = read_llm_record(weights_dir, repo_id)
    path = llm_dir(weights_dir, repo_id)
    family = json.loads((path / "config.json").read_text(encoding="utf8"))["model_type"]
    if family not in _FAMILIES:
        raise ValueError(f"no settings for model family {family!r} ({repo_id}); known: {sorted(_FAMILIES)}")
    llm = LLM(
        model=str(path),
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        reasoning_parser=_FAMILIES[family]["reasoning_parser"],
    )
    return LlmEngine(llm, record, family)


def final_json(text: str) -> str:
    """The JSON object that ends `text` (after any reasoning before it), or "" if none does."""
    text = text.rstrip()
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if end == len(text) and isinstance(obj, dict):
            return text[start:end]
    return ""


def _hash_files(directory: Path) -> dict[str, str]:
    files = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = path.relative_to(directory)
        if rel.parts[0] == _HUB_METADATA:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(_CHUNK):
                digest.update(chunk)
        files[rel.as_posix()] = digest.hexdigest()
    return files


def _combined_hash(files: dict[str, str]) -> str:
    lines = "".join(f"{rel}\t{sha}\n" for rel, sha in sorted(files.items()))
    return hashlib.sha256(lines.encode("utf8")).hexdigest()


def _hub_commit(repo_id: str, revision: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().model_info(repo_id, revision=revision).sha


def _hub_download(repo_id: str, commit: str, dest: Path) -> None:
    from huggingface_hub import HfApi, snapshot_download

    # vLLM reads only the top level; gpt-oss also ships original/ and metal/ copies of its weights.
    top_level = [f for f in HfApi().list_repo_files(repo_id, revision=commit) if "/" not in f]
    snapshot_download(repo_id, revision=commit, local_dir=dest, allow_patterns=top_level)
