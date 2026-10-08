"""Submitting a candidate: bundle datasets uploaded, the Submission notebook pushed and submitted.

Runs on the Windows host in the Prep Env, the only place with the Kaggle token (the containers
hold none, ADR-0007). `plan_submission` reads a built bundle (`rsna.infer.bundle`: the code,
decoder-wheels and checkpoints dataset folders and their zips) and decides which datasets changed
since their last upload, by a hash of each folder's file contents recorded in a state file, so a
rebuild that only touched file times uploads nothing. `submit_candidate` uploads the changed zips
as new versions of the private datasets `<owner>/<dataset>` (creating a missing one), waits until
Kaggle has processed them, pushes the Submission notebook as a new version of
`<owner>/NOTEBOOK_SLUG` (internet off, GPU T4 x2, pinned to its original Kaggle Runtime, the
three datasets and the competition attached), waits for that version's run on the placeholder test
set, then submits it to the competition. When Kaggle refuses the scripted code-competition
submission, the result carries the clicks that do it instead. All Kaggle calls go through the
`Kaggle` protocol; `KaggleApiClient` is the real one.
"""

import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

from rsna.infer.bundle import (
    CHECKPOINTS_DATASET,
    CHECKPOINTS_MARKER,
    CODE_DATASET,
    CODE_MARKER,
    WHEELS_DATASET,
    WHEELS_MARKER,
)

COMPETITION = "rsna-knee-abnormality-detection"
NOTEBOOK_SLUG = "rsna-knee-submission"
NOTEBOOK = Path("notebooks/submission.ipynb")
SUBMISSION_FILE = "submission.csv"
DATASETS = (
    (CODE_DATASET, CODE_MARKER),
    (WHEELS_DATASET, WHEELS_MARKER),
    (CHECKPOINTS_DATASET, CHECKPOINTS_MARKER),
)
# The scoring hardware (note 004): GPU T4 x2, so the CPU count and RAM match.
MACHINE_SHAPE = "NvidiaTeslaT4"
# Kaggle's license name for a new dataset; the datasets stay private (rules: no redistribution).
LICENSE = "other"
DATASET_METADATA = "dataset-metadata.json"
KERNEL_METADATA = "kernel-metadata.json"
T = TypeVar("T")
# How long after a push an ended status may still be the previous version's (`_RunWatch`).
STALE_S = 600
RUN_DONE = ("complete", "error", "cancel_acknowledged", "cancel_requested")


@dataclass(frozen=True)
class DatasetVersion:
    """A Kaggle dataset's processing `status` (`ready`, `failed`, ...) and version number."""

    status: str
    number: int


class SubmissionRefusedError(Exception):
    """Kaggle did not accept the scripted code-competition submission; the message says why."""


class Kaggle(Protocol):
    """The Kaggle calls a submission makes. `ref` is `<owner>/<slug>`."""

    def dataset_version(self, ref: str) -> DatasetVersion | None:
        """The dataset's processing state, or None when it does not exist."""

    def upload_dataset(self, folder: Path, *, new: bool, notes: str) -> None:
        """Upload `folder`'s files as a new version, or with `new` as a new private dataset.

        `folder` holds its `DATASET_METADATA`. Raises RuntimeError when Kaggle refuses.
        """

    def push_notebook(self, folder: Path) -> int:
        """Push the notebook in `folder`, return its new version number; Kaggle starts its run.

        `folder` holds its `KERNEL_METADATA`. Raises RuntimeError when Kaggle refuses.
        """

    def notebook_status(self, ref: str) -> tuple[str, str] | None:
        """(status, failure message) of the notebook's latest run; None when there is no notebook.

        The status is lower case: `queued`, `running`, `complete`, `error`, ...
        """

    def submit(self, kernel: str, version: int, message: str) -> str:
        """Submit notebook version `version`'s `SUBMISSION_FILE`; returns Kaggle's message.

        Raises SubmissionRefusedError.
        """


@dataclass(frozen=True)
class DatasetUpload:
    """One bundle dataset: its `ref` on Kaggle, the `archive` zip to upload, its folder's hash.

    `changed` says whether that hash differs from the last recorded upload.
    """

    name: str
    ref: str
    archive: Path
    sha256: str
    changed: bool


@dataclass(frozen=True)
class Plan:
    """What a submission would do.

    `uploads` in `DATASETS` order, the notebook `kernel` ref, the bundle's `commit` and the default
    submission `message`.
    """

    owner: str
    commit: str
    uploads: list[DatasetUpload]
    kernel: str
    message: str

    def describe(self) -> str:
        """The plan as console lines, for a dry run."""
        lines = [f"bundle at commit {self.commit}"]
        for upload in self.uploads:
            size = upload.archive.stat().st_size / 1e6
            verb = "upload" if upload.changed else "skip (unchanged)"
            lines.append(
                f"  {upload.ref}: {verb}, {upload.archive.name} {size:.1f} MB, sha256 {upload.sha256[:12]}"
            )
        lines.append(
            f"  push {self.kernel} from {NOTEBOOK.as_posix()} at {self.commit[:7]}: internet off, "
            f"{MACHINE_SHAPE}, original Kaggle Runtime"
        )
        lines.append(f"  submit to {COMPETITION}: {self.message!r}")
        return "\n".join(lines)


@dataclass(frozen=True)
class SubmitResult:
    """How a submission ended.

    `status` is `submitted`, `manual` (the `message` holds the clicks) or `failed`; `version` is
    the pushed notebook version, if any.
    """

    status: str
    message: str
    version: int | None = None


def plan_submission(bundle: Path, state_file: Path, *, owner: str) -> Plan:
    """Read the bundle under `bundle` (`scripts/build_bundle.py`'s output) into a `Plan`.

    A dataset is `changed` unless `state_file` (written by `submit_candidate`) records the same
    content hash for it. Reads every bundled file once to hash it.

    Raises:
        FileNotFoundError: a dataset folder lacks its marker, or its zip is missing.
        ValueError: the bundle's commit is unknown or `-dirty`; a Submission comes from a commit.
    """
    state = _read_state(state_file)
    markers = {}
    uploads = []
    for name, marker in DATASETS:
        folder = bundle / name
        if not (folder / marker).is_file():
            raise FileNotFoundError(
                f"{folder / marker} does not exist: run scripts/build_bundle.py --experiment <id>"
            )
        archive = bundle / f"{name}.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"{archive} does not exist: rerun scripts/build_bundle.py")
        markers[name] = json.loads((folder / marker).read_text(encoding="utf8"))
        digest = folder_sha256(folder)
        uploads.append(DatasetUpload(name, f"{owner}/{name}", archive, digest, state.get(name) != digest))
    commit = markers[CODE_DATASET].get("git_commit")
    if not commit or commit.endswith("-dirty"):
        raise ValueError(f"the bundle's commit is {commit!r}: commit, then rerun scripts/build_bundle.py")
    return Plan(
        owner, commit, uploads, f"{owner}/{NOTEBOOK_SLUG}", _message(commit, markers[CHECKPOINTS_DATASET])
    )


def folder_sha256(folder: Path) -> str:
    """Hex sha256 over the relative POSIX paths and contents of every file under `folder`."""
    total = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        total.update(path.relative_to(folder).as_posix().encode() + b"\0")
        with path.open("rb") as file:
            total.update(hashlib.file_digest(file, "sha256").digest())
    return total.hexdigest()


def submit_candidate(
    plan: Plan,
    kaggle: Kaggle,
    *,
    stage: Path,
    notebook: str,
    state_file: Path,
    log: logging.Logger,
    message: str | None = None,
    poll_s: float = 30,
    dataset_timeout_s: float = 3600,
    run_timeout_s: float = 3 * 3600,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> SubmitResult:
    """Upload the changed datasets, push `notebook` (the .ipynb text), wait for its run, submit.

    Each upload goes through a folder under `stage` holding the zip (hard-linked where possible)
    and its `DATASET_METADATA`; the notebook through `stage/notebook/`. A dataset's hash goes into
    `state_file` once Kaggle reports its new version `ready`, so a failed upload is retried next
    time. `message` (default: the plan's) describes the submission. Waits are polled every
    `poll_s` seconds, up to `dataset_timeout_s` per dataset and `run_timeout_s` for the notebook's
    run on the placeholder test set.

    Returns `failed` when a dataset or the notebook run fails or times out, `manual` with the
    clicks when Kaggle refuses the submission, `submitted` otherwise. Kaggle errors other than a
    refused submission propagate.
    """
    wait = _Waiter(poll_s, sleep, clock)
    for upload in plan.uploads:
        if not upload.changed:
            log.info("%s unchanged (sha256 %s), not uploaded", upload.ref, upload.sha256[:12])
            continue
        before = kaggle.dataset_version(upload.ref)
        folder = _stage_dataset(stage / upload.name, upload)
        notes = f"{plan.commit}, content sha256 {upload.sha256[:12]}"
        log.info("uploading %s (%.1f MB)", upload.ref, upload.archive.stat().st_size / 1e6)
        kaggle.upload_dataset(folder, new=before is None, notes=notes)
        after = wait.until(
            lambda u=upload, b=before: _processed(kaggle.dataset_version(u.ref), b), dataset_timeout_s
        )
        if after is None or after.status != "ready":
            state = "did not finish processing" if after is None else f"is {after.status}"
            return SubmitResult(
                "failed",
                f"{upload.ref}'s new version {state}: see https://www.kaggle.com/datasets/{upload.ref}",
            )
        _record(state_file, upload)
        log.info("%s version %d ready", upload.ref, after.number)

    page = f"https://www.kaggle.com/code/{plan.kernel}"
    if kaggle.notebook_status(plan.kernel) is None:
        # A push to a missing slug would create a new notebook, pinned to today's Kaggle Runtime.
        return SubmitResult(
            "failed",
            f"no notebook at {page}: the Submission notebook's slug must be {NOTEBOOK_SLUG} "
            "(note 004 created it in the web UI, pinned to the original environment)",
        )
    folder = _stage_notebook(stage / "notebook", plan, notebook)
    version = kaggle.push_notebook(folder)
    log.info(
        "pushed %s version %d; its run on the placeholder test set started: %s", plan.kernel, version, page
    )
    started = clock()
    run = wait.until(_RunWatch(kaggle, plan.kernel, started, clock).finished, run_timeout_s)
    if run is None:
        return SubmitResult(
            "failed",
            f"{plan.kernel} version {version} still runs after {run_timeout_s / 60:.0f} min: watch {page}; "
            f"when it is complete, submit it with scripts/submit.py --version {version}",
            version,
        )
    status, failure = run
    if status != "complete":
        return SubmitResult(
            "failed", f"{plan.kernel} version {version} ended {status}: {failure} ({page}, Logs)", version
        )
    log.info("%s version %d complete in %.0f s (push to end)", plan.kernel, version, clock() - started)
    return _submit(kaggle, plan.owner, version, message or plan.message, log)


def submit_version(
    kaggle: Kaggle, *, owner: str, version: int, message: str, log: logging.Logger
) -> SubmitResult:
    """Submit an already-run version of `<owner>/NOTEBOOK_SLUG`; `manual` with clicks if refused."""
    return _submit(kaggle, owner, version, message, log)


def manual_steps(owner: str, version: int, message: str) -> str:
    """The clicks that submit notebook version `version` on the Kaggle web site."""
    return "\n".join(
        [
            f"1. Open https://www.kaggle.com/competitions/{COMPETITION} and press Submit Prediction.",
            (
                f"2. Notebook: {NOTEBOOK_SLUG} (https://www.kaggle.com/code/{owner}/{NOTEBOOK_SLUG}), "
                f"Version {version}, output file {SUBMISSION_FILE}."
            ),
            f"3. Description: {message}",
            "4. Submit. The score appears under My Submissions when the rerun on the hidden test set ends.",
        ]
    )


def _submit(kaggle: Kaggle, owner: str, version: int, message: str, log: logging.Logger) -> SubmitResult:
    kernel = f"{owner}/{NOTEBOOK_SLUG}"
    try:
        answer = kaggle.submit(kernel, version, message)
    except SubmissionRefusedError as refusal:
        steps = manual_steps(owner, version, message)
        return SubmitResult(
            "manual", f"Kaggle refused the scripted submission ({refusal}); submit by hand:\n{steps}", version
        )
    log.info("submitted %s version %d to %s: %s", kernel, version, COMPETITION, answer)
    return SubmitResult(
        "submitted",
        f"{kernel} version {version} submitted ({answer}); the score: "
        f"https://www.kaggle.com/competitions/{COMPETITION}/submissions or scripts/submit.py --status",
        version,
    )


def _message(commit: str, checkpoints: dict) -> str:
    experiments = list(dict.fromkeys(unit["experiment"] for unit in checkpoints["units"]))
    message = f"{'+'.join(experiments)} @{commit[:7]}"
    if proxies := checkpoints.get("proxies"):
        message += ", proxies " + ", ".join(f"{finding}<-{source}" for finding, source in proxies.items())
    return message


def _processed(current: DatasetVersion | None, before: DatasetVersion | None) -> DatasetVersion | None:
    if current is None:
        return None
    if current.status in ("failed", "deleted") and (before is None or before.status != current.status):
        return current
    # The old version stays `ready` until the new one exists, so wait for the number to move.
    if before is not None and current.number <= before.number:
        return None
    return current if current.status == "ready" else None


class _RunWatch:
    # The status is the notebook's latest session, which right after a push can still be the
    # previous version's: an end counts once the new run was seen, or after `STALE_S`.
    def __init__(self, kaggle: Kaggle, kernel: str, pushed: float, clock: Callable[[], float]) -> None:
        self.kaggle, self.kernel, self.pushed, self.clock = kaggle, kernel, pushed, clock
        self.seen_running = False

    def finished(self) -> tuple[str, str] | None:
        run = self.kaggle.notebook_status(self.kernel)
        if run is None or run[0] not in RUN_DONE:
            self.seen_running = self.seen_running or run is not None
            return None
        return run if self.seen_running or self.clock() - self.pushed >= STALE_S else None


class _Waiter:
    def __init__(self, poll_s: float, sleep: Callable[[float], None], clock: Callable[[], float]) -> None:
        self.poll_s, self.sleep, self.clock = poll_s, sleep, clock

    def until(self, check: Callable[[], T | None], timeout_s: float) -> T | None:
        deadline = self.clock() + timeout_s
        while (result := check()) is None:
            if self.clock() >= deadline:
                return None
            self.sleep(self.poll_s)
        return result


def _stage_dataset(folder: Path, upload: DatasetUpload) -> Path:
    _fresh(folder)
    target = folder / upload.archive.name
    try:
        os.link(upload.archive, target)
    except OSError:
        shutil.copy2(upload.archive, target)
    metadata = {"id": upload.ref, "title": upload.name, "licenses": [{"name": LICENSE}]}
    (folder / DATASET_METADATA).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    return folder


def _stage_notebook(folder: Path, plan: Plan, notebook: str) -> Path:
    _fresh(folder)
    (folder / NOTEBOOK.name).write_text(notebook, encoding="utf8")
    metadata = {
        "id": plan.kernel,
        "title": NOTEBOOK_SLUG,
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": MACHINE_SHAPE,
        "docker_image_pinning_type": "original",
        "dataset_sources": [upload.ref for upload in plan.uploads],
        "competition_sources": [COMPETITION],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / KERNEL_METADATA).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    return folder


def _fresh(folder: Path) -> None:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)


def _read_state(state_file: Path) -> dict[str, str]:
    if not state_file.is_file():
        return {}
    return json.loads(state_file.read_text(encoding="utf8"))


def _record(state_file: Path, upload: DatasetUpload) -> None:
    state = _read_state(state_file) | {upload.name: upload.sha256}
    state_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")
    temporary.replace(state_file)


class KaggleApiClient:
    """`Kaggle` over the `kaggle` package (the Prep Env's, 2.2.4), authenticated from `~/.kaggle`.

    Raises `RuntimeError` at construction when no credential is found.
    """

    def __init__(self) -> None:
        from kaggle.api.kaggle_api_extended import KaggleApi

        self.api = KaggleApi()
        try:
            self.api.authenticate()
        except (OSError, ValueError, SystemExit) as error:  # it exits on a missing credential
            raise RuntimeError(f"no Kaggle credential: {error}") from None

    @property
    def username(self) -> str:
        """The authenticated Kaggle user name, the owner of the datasets and the notebook."""
        return str(self.api.get_config_value("username"))

    def dataset_version(self, ref: str) -> DatasetVersion | None:
        """`Kaggle.dataset_version`; a dataset Kaggle hides (403) or lacks (404) is None."""
        from requests import HTTPError

        try:
            answer = json.loads(self.api.dataset_status(ref, format="json(status,current_version_number)"))
        except HTTPError as error:
            if error.response is not None and error.response.status_code in (403, 404):
                return None
            raise
        return DatasetVersion(answer["status"], int(answer["current_version_number"] or 0))

    def upload_dataset(self, folder: Path, *, new: bool, notes: str) -> None:
        """`Kaggle.upload_dataset`."""
        if new:
            response = self.api.dataset_create_new(str(folder), public=False, quiet=True)
        else:
            response = self.api.dataset_create_version(str(folder), notes, quiet=True)
        if response is None or str(response.status).lower() != "ok":
            raise RuntimeError(f"upload of {folder} refused: {getattr(response, 'error', None)}")

    def push_notebook(self, folder: Path) -> int:
        """`Kaggle.push_notebook`; also refuses inputs Kaggle could not attach."""
        response = self.api.kernels_push(str(folder))
        if response.error:
            raise RuntimeError(f"notebook push refused: {response.error}")
        if invalid := response.invalid_dataset_sources or response.invalid_competition_sources:
            raise RuntimeError(f"notebook pushed, but these inputs could not be attached: {invalid}")
        return int(response.version_number)

    def notebook_status(self, ref: str) -> tuple[str, str] | None:
        """`Kaggle.notebook_status`; a notebook Kaggle hides (403) or lacks (404) is None."""
        from requests import HTTPError

        try:
            response = self.api.kernels_status(ref)
        except ValueError:  # how kaggle 2.2.4 reports a 401/403
            return None
        except HTTPError as error:
            if error.response is not None and error.response.status_code == 404:
                return None
            raise
        return _enum_name(response.status), response.failure_message or ""

    def submit(self, kernel: str, version: int, message: str) -> str:
        """`Kaggle.submit`; an HTTP error or a refused argument is a refusal."""
        from requests import HTTPError

        try:
            response = self.api.competition_submit_code(
                SUBMISSION_FILE, message, COMPETITION, kernel, version, quiet=True
            )
        except (HTTPError, ValueError) as error:
            detail = getattr(getattr(error, "response", None), "text", "")
            raise SubmissionRefusedError(f"{error} {detail}".strip()) from None
        return str(getattr(response, "message", "") or "accepted")

    def submissions(self, limit: int = 10) -> list[dict]:
        """The latest submissions, newest first: date, description, status, public score."""
        rows = self.api.competition_submissions(COMPETITION, page_size=limit) or []
        return [
            {
                "date": str(row.date),
                "description": row.description,
                "status": _enum_name(row.status),
                "public_score": row.public_score,
            }
            for row in rows
            if row is not None
        ]


def _enum_name(value: object) -> str:
    return getattr(value, "name", str(value)).lower()
