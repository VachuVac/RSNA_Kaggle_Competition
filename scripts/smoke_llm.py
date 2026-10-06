"""Smoke test of a fetched LLM: load it in vLLM and answer one invented Report as JSON.

Run in the `label` service, after `scripts/fetch_llm.py --model <id>`:

    python scripts/smoke_llm.py --model Qwen/Qwen3-32B-AWQ [--max-model-len 6144] [--batch 16]

Loads the model on the first visible GPU (`CUDA_VISIBLE_DEVICES`, 3 in the `label` service) with
a context of `--max-model-len` tokens; vLLM refuses to start if the KV cache cannot hold one such
context. Then answers the Report below once alone and once as a batch of `--batch` copies, greedy
and constrained to the labelling run's JSON Schema. Prints the answer, its agreement with the
statuses the Report was written to have, and a Markdown row of measurements for the ticket: load
time, GPU memory in use, tokens/s alone and batched. Exits 1 when the answer is not valid JSON
with a known status for every Finding.

The Report is invented for this script, not taken from `train.csv` (spec story 2). The prompt,
schema and parsing are the labelling run's own, with Finding definitions v0
(`rsna.preprocess.labelling`).
"""

import argparse
import os
import sys
import time
from pathlib import Path

from vllm.third_party import pynvml

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.preprocess.labelling import (
    AnswerError,
    answer_schema,
    build_conversation,
    definitions_path,
    load_definitions,
    parse_answer,
)
from rsna.preprocess.llm import open_llm

REPORT = """MRI of the right knee.
Clinical information: twisting injury while skiing two weeks ago, giving way.
Findings: The anterior cruciate ligament is discontinuous at its femoral attachment, consistent
with a complete tear. Bone marrow oedema in the lateral femoral condyle and the posterolateral
tibial plateau in keeping with bone bruising; no fracture line is seen. The medial collateral
ligament is thickened with surrounding soft-tissue oedema, compatible with a low-grade sprain.
Horizontal tear of the posterior horn of the medial meniscus reaching the inferior surface. The
lateral meniscus is intact. Moderate joint effusion. No popliteal cyst. Articular cartilage is
preserved in all three compartments, without osteophytes. No synovial thickening.
Impression: Complete ACL tear with bone bruising. Medial meniscal tear."""

# The statuses this Report was written to have; MCL (a sprain) is a borderline case left out.
EXPECTED = {
    "ACL": "present",
    "Medial Meniscus": "present",
    "Lateral Meniscus": "absent",
    "Medial OA": "absent",
    "Lateral OA": "absent",
    "PF OA": "absent",
    "Effusion": "present",
    "Synovitis": "absent",
    "Baker's": "absent",
    "Contusion": "present",
    "Fracture": "absent",
}

DEFINITIONS = definitions_path(DEFAULT_PATHS_YAML.parent / "labels", "v0")


def parse_statuses(answer_json: str) -> dict[str, str] | None:
    """Finding → status from the model's JSON, or None when it is not a complete valid answer."""
    try:
        return {finding: status for finding, (status, _) in parse_answer(answer_json).items()}
    except AnswerError:
        return None


def gpu_memory() -> tuple[int, int]:
    """Bytes in use and in total on the first visible GPU, all processes together.

    From NVML, which numbers GPUs as the host does; vLLM's engine runs in another process, and
    under WSL2 `torch.cuda.mem_get_info` saw only this one's.
    """
    index = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    pynvml.nvmlInit()
    try:
        info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(index))
    finally:
        pynvml.nvmlShutdown()
    return info.used, info.total


def main(argv: list[str] | None = None) -> int:
    """Load, answer, print. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="Hugging Face repo id fetched by fetch_llm.py")
    parser.add_argument("--max-model-len", type=int, default=6144, help="context in tokens (default: 6144)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92, help="share vLLM may claim")
    parser.add_argument("--max-tokens", type=int, default=2048, help="answer cap in tokens (default: 2048)")
    parser.add_argument("--batch", type=int, default=16, help="copies answered together (default: 16)")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    start = time.perf_counter()
    engine = open_llm(
        paths.weights,
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    load_s = time.perf_counter() - start
    used, total = gpu_memory()

    conversation = build_conversation(REPORT, load_definitions(DEFINITIONS))
    schema = answer_schema()
    start = time.perf_counter()
    (single,) = engine.answer([conversation], schema, args.max_tokens)
    single_s = time.perf_counter() - start
    start = time.perf_counter()
    batch = engine.answer([conversation] * args.batch, schema, args.max_tokens)
    batch_s = time.perf_counter() - start

    print(single.raw)
    found = parse_statuses(single.json)
    if found is None:
        print(f"\nno valid answer ({single.output_tokens} tokens generated)", file=sys.stderr)
    else:
        agree = sum(found[f] == s for f, s in EXPECTED.items())
        print(f"\nagrees with the written statuses on {agree}/{len(EXPECTED)} Findings")
        for f, s in EXPECTED.items():
            if found[f] != s:
                print(f"  {f}: {found[f]} (written as {s})")
    valid = sum(parse_statuses(a.json) is not None for a in batch)
    batch_tokens = sum(a.output_tokens for a in batch)
    print(f"\nrecord hash {engine.record['hash']} ({engine.record['revision']})")
    print("| model | load s | GPU GiB held | prompt tok | answer tok | tok/s alone | tok/s batched | valid |")
    print("|---|---|---|---|---|---|---|---|")
    print(
        f"| {args.model} | {load_s:.0f} | {used / 2**30:.1f} / {total / 2**30:.1f} "
        f"| {single.prompt_tokens} | {single.output_tokens} | {single.output_tokens / single_s:.1f} "
        f"| {batch_tokens / batch_s:.1f} (×{args.batch}) | {int(found is not None)} + {valid}/{args.batch} |"
    )
    return 0 if found is not None else 1


if __name__ == "__main__":
    sys.exit(main())
