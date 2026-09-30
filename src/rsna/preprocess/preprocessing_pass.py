"""The Preprocessing Pass: every Series listed in the manifest through the transform into the Cache.

Orchestration only. Slice paths come from the manifest and are composed with
`rsna.data.raw.slice_path` under any raw root (`Z:` in the Prep Env, the Raw Data sample in the
Training Container), so the Raw Data is never enumerated (CLAUDE.md hard rule 2). Each Series
goes through `rsna.data.transform.transform_series` (docs/adr/0008) in a spawn-safe process
pool, each worker reading its Slices with a few threads (the share is latency-bound) and OpenCV
held to one thread. A worker writes the Series' array and then its record through
`rsna.data.cache`, so the pass resumes: a Series with a record is skipped, and the index and
exclusions table are assembled from all records at the end. A Series whose transform raises is
`failed`, gets no record (the next run retries it) and aborts the run when more than
`MAX_FAILED_FRACTION` of the index would be failed. `verify_cache` then checks a finished Cache
version against the Series table, as `verify_manifest` checks the manifest. The entry point is
`scripts/preprocess.py`.
"""

import logging
import multiprocessing
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data import cache
from rsna.data.raw import SPLIT_DIRS, slice_path
from rsna.data.transform import ODD_GEOMETRY_FIELDS, TransformParams, transform_series
from rsna.preprocess.manifest import SERIES_KEY, SeriesId

log = logging.getLogger(__name__)

# Above this share of failed Series the failure is systemic (a bug, a dropped share), not the data.
MAX_FAILED_FRACTION = 0.01
PROGRESS_EVERY_S = 30.0


class PassAbortedError(RuntimeError):
    """Too many Series failed; the run wrote no index and no exclusions table."""


@dataclass(frozen=True)
class PassResult:
    """What one run did: the Cache version `directory` and Series counts of this run.

    `processed` went through the transform (including `failed`), `skipped` already had a
    record, `failed` raised.
    """

    directory: Path
    processed: int
    skipped: int
    failed: int


@dataclass(frozen=True)
class _Task:
    directory: Path
    params: TransformParams
    threads: int
    split: str
    study: str
    series: str
    paths: tuple[Path, ...]
    n_bytes: int


@dataclass(frozen=True)
class _Outcome:
    task: _Task
    row: dict
    failed: bool


def run_pass(
    manifest: pd.DataFrame,
    raw: Path,
    cache_root: Path,
    params: TransformParams,
    *,
    git_commit: str | None = None,
    split: str | None = None,
    limit: int | None = None,
    workers: int = 1,
    threads: int = 1,
) -> PassResult:
    """Transform the Series of `manifest` not yet in the Cache version and write its tables.

    `manifest` needs the `SERIES_KEY` and `SOPInstanceUID` columns (the manifest, or the Raw
    Data sample's index) and, for the MB/s log, `size_bytes`; rows whose split is not a Raw
    Data split (the sample's `reference/` files) are ignored. Slices are read from under `raw`.
    Writes into `cache.version_dir(cache_root, params)`: `params.json` (with `git_commit`), then
    per Series its array (none for `empty` / `constant`) and record, and at the end the index
    and exclusions table over every Series of `manifest` recorded in that version, plus this
    run's `failed` ones. `split` keeps one split; `limit` processes only the first `limit`
    Series (identifier order) not yet recorded. `workers` > 1 runs Series in that many spawned
    processes, 1 runs them in this process; each reads a Series' Slices with `threads` threads.
    OpenCV is held to one thread per process. Progress and throughput go to this module's
    logger.

    Raises:
        ValueError: the version directory was built with other parameters or another commit.
        PassAbortedError: more than `MAX_FAILED_FRACTION` of the index would be `failed` (raised as
            soon as that is certain, queued Series dropped); the index and exclusions table are
            then absent.
    """
    directory = cache.version_dir(cache_root, params)
    cache.write_params(directory, params, git_commit)
    cache.remove_tables(directory)
    slices = manifest[manifest["split"].isin(SPLIT_DIRS)]
    # Only records of Series in this manifest: a Raw Data sample run into the same Cache root
    # must not leak into the full run's index.
    listed = set(slices["SeriesInstanceUID"])
    recorded = cache.finished_series(directory) & listed
    selection = slices[slices["split"] == split] if split else slices
    pending = [t for t in _tasks(selection, raw, directory, params, threads) if t.series not in recorded]
    skipped = selection["SeriesInstanceUID"].nunique() - len(pending)
    tasks = pending[:limit]
    log.info(
        "%s: %d Series to process, %d of the selection already in the Cache; %d workers x %d threads",
        directory, len(tasks), skipped, workers, threads,
    )  # fmt: skip

    # The index can hold at most every recorded Series plus every task, so failures beyond this
    # share of that already guarantee the abort: stop at once instead of failing the rest (a
    # dropped share fails every remaining Series).
    max_failed = MAX_FAILED_FRACTION * (len(recorded) + len(tasks))
    failed_rows = [o.row for o in _run(tasks, workers, max_failed) if o.failed]
    rows, exclusions = cache.read_series_records(directory, sorted(cache.finished_series(directory) & listed))
    index = _index(rows + failed_rows)
    n_failed = len(failed_rows)
    if n_failed > MAX_FAILED_FRACTION * len(index):
        raise PassAbortedError(_abort_message(n_failed, len(index), directory))
    cache.write_index(directory, index)
    excluded = pd.DataFrame(exclusions, columns=list(cache.EXCLUDED_COLUMNS))
    cache.write_exclusions(directory, excluded.sort_values(["SeriesInstanceUID", "SOPInstanceUID"]))
    return PassResult(directory, processed=len(tasks), skipped=skipped, failed=n_failed)


def _abort_message(n_failed: int, n_series: int, directory: Path) -> str:
    return (
        f"{n_failed} of {n_series} Series failed (limit {MAX_FAILED_FRACTION:.0%}); "
        f"no index written to {directory}; see the log for the errors"
    )


def _tasks(
    slices: pd.DataFrame, raw: Path, directory: Path, params: TransformParams, threads: int
) -> Iterator[_Task]:
    sizes = slices["size_bytes"] if "size_bytes" in slices else pd.Series(0, index=slices.index)
    for (split, study, series), group in slices.assign(size_bytes=sizes).groupby(SERIES_KEY, sort=True):
        paths = tuple(slice_path(raw, split, study, series, sop) for sop in group["SOPInstanceUID"])
        yield _Task(directory, params, threads, split, study, series, paths, int(group["size_bytes"].sum()))


def _run(tasks: list[_Task], workers: int, max_failed: float) -> Iterator[_Outcome]:
    progress = _Progress(len(tasks))
    if workers > 1 and tasks:
        # spawn: the only start method on Windows (the Prep Env), so Linux runs test the same path.
        context = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(workers, mp_context=context, initializer=_one_opencv_thread)
        try:
            futures = {pool.submit(_process, task): task for task in tasks}
            for future in as_completed(futures):
                yield progress.count(_outcome(futures[future], future.result), max_failed)
        finally:
            # On an interruption or an abort, drop the queued Series instead of finishing them.
            pool.shutdown(wait=True, cancel_futures=True)
    else:
        _one_opencv_thread()
        for task in tasks:
            yield progress.count(_outcome(task, partial(_process, task)), max_failed)
    progress.log()


def _one_opencv_thread() -> None:
    import cv2

    cv2.setNumThreads(1)  # parallelism comes from the worker processes (spec: Pass module)


def _process(task: _Task) -> dict:
    """Transform one Series and write it into the Cache; returns its index row."""
    array, record = transform_series(task.paths, task.params, threads=task.threads)
    return cache.write_series(task.directory, _ids(task), array, record)


def _outcome(task: _Task, deferred_process: Callable[[], dict]) -> _Outcome:
    try:
        return _Outcome(task, deferred_process(), failed=False)
    # Any error fails this Series only; MAX_FAILED_FRACTION turns a systemic one into an abort.
    except Exception as error:
        log.exception("failed %s/%s/%s", task.split, task.study, task.series)
        row = {**_ids(task), "status": "failed", "n_listed": len(task.paths), "error": repr(error)}
        return _Outcome(task, row, failed=True)


def _ids(task: _Task) -> dict[str, str]:
    return {"split": task.split, "StudyInstanceUID": task.study, "SeriesInstanceUID": task.series}


def _index(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=[*SERIES_KEY, "status"])
    return pd.DataFrame(rows).sort_values(SERIES_KEY, kind="stable").reset_index(drop=True)


class _Progress:
    """Logs done/total, Series/s, Slices/s and MB/s every `PROGRESS_EVERY_S` and at the end."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.done = self.failed = self.slices = self.bytes = 0
        self.start = self.last = time.monotonic()

    def count(self, outcome: _Outcome, max_failed: float) -> _Outcome:
        """Count `outcome`; raises `PassAbortedError` once more than `max_failed` Series failed."""
        self.done += 1
        self.failed += outcome.failed
        if self.failed > max_failed:
            self.log()
            raise PassAbortedError(f"{self.failed} of {self.total} Series of this run failed, stopped early")
        self.slices += len(outcome.task.paths)
        self.bytes += outcome.task.n_bytes
        if time.monotonic() - self.last >= PROGRESS_EVERY_S:
            self.log()
        return outcome

    def log(self) -> None:
        self.last = time.monotonic()
        elapsed = max(self.last - self.start, 1e-9)
        rate = self.done / elapsed
        eta = (self.total - self.done) / rate if rate else float("nan")
        log.info(
            "%d/%d Series (%d failed) in %.0f s: %.2f Series/s, %.1f Slices/s, %.1f MB/s; ETA %.0f min",
            self.done, self.total, self.failed, elapsed, rate, self.slices / elapsed,
            self.bytes / elapsed / 1e6, eta / 60,
        )  # fmt: skip


@dataclass(frozen=True)
class CacheReport:
    """Outcome of `verify_cache`. `ok` is False when the Cache cannot be trusted for training.

    Identifier lists are sorted `(split, StudyInstanceUID, SeriesInstanceUID)`;
    `shape_mismatches` pairs a Series with what was found against what the index implies,
    `failed_series` with its error. The counts map a status, an exclusion reason or an order
    key to its number of Series (Slices for reasons), most frequent first. `odd_geometry` maps
    each of `ODD_GEOMETRY_FIELDS`, without its `kept_` prefix, to (kept Slices, Series with any),
    or `None` when the index does not record it.
    """

    directory: Path
    n_indexed: int
    n_table: int
    missing_series: list[SeriesId] = field(default_factory=list)
    extra_series: list[SeriesId] = field(default_factory=list)
    ok_without_array: list[SeriesId] = field(default_factory=list)
    shape_mismatches: list[tuple[SeriesId, str]] = field(default_factory=list)
    statuses: dict[str, int] = field(default_factory=dict)
    exclusion_reasons: dict[str, int] = field(default_factory=dict)
    order_keys: dict[str, int] = field(default_factory=dict)
    failed_series: list[tuple[SeriesId, str]] = field(default_factory=list)
    odd_geometry: dict[str, tuple[int, int] | None] = field(default_factory=dict)

    @property
    def problems(self) -> list[str]:
        """What makes the Cache untrustworthy; `failed` and extra Series are only reported."""
        found = {
            "missing Series": self.missing_series,
            "ok Series without an array": self.ok_without_array,
            "arrays disagreeing with the index": self.shape_mismatches,
        }
        return [name for name, items in found.items() if items]

    @property
    def ok(self) -> bool:
        """True unless a Series is missing, or an `ok` Series' array is absent or wrong."""
        return not self.problems

    def format(self, max_listed: int = 20) -> str:
        """Human-readable report; long identifier lists are truncated to `max_listed`."""
        lines = [
            f"Cache version: {self.directory}",
            f"Series in index: {self.n_indexed:,} (table: {self.n_table:,})",
            f"Series in table but missing from the index: {len(self.missing_series)}",
            *_listed(self.missing_series, max_listed),
            f"Series in the index but not in table: {len(self.extra_series)}",
            *_listed(self.extra_series, max_listed),
            f"ok Series without an array: {len(self.ok_without_array)}",
            *_listed(self.ok_without_array, max_listed),
            f"arrays whose shape or dtype disagrees with the index: {len(self.shape_mismatches)}",
            *_listed([(*i, message) for i, message in self.shape_mismatches], max_listed),
            (
                f"failed Series: {len(self.failed_series)} "
                f"({_share(len(self.failed_series), self.n_indexed)} of the index)"
            ),
            *_listed([(*i, error) for i, error in self.failed_series], max_listed),
            "status: " + _counts(self.statuses),
            "excluded Slices by reason: " + _counts(self.exclusion_reasons),
            "order keys: " + _counts(self.order_keys),
            "kept Slices with odd geometry: "
            + ", ".join(f"{k} {_slices_in_series(v)}" for k, v in self.odd_geometry.items()),
            "verdict: " + ("OK" if self.ok else f"FAILED ({', '.join(self.problems)})"),
        ]
        return "\n".join(lines)


def verify_cache(directory: Path, series_table: pd.DataFrame) -> CacheReport:
    """Check the finished Cache version `directory` against the Series table (`load_series_table`).

    Reads the index, the exclusions table and `params.json` through `rsna.data.cache` and opens
    every `ok` Series' array memory-mapped (only its header is read). An `ok` Series must have
    an array of shape `(n_kept, size, size)` and dtype uint8, `size` from the parameters.
    `failed` Series are listed with the error the index keeps. `series_table` needs the
    `SERIES_KEY` columns.

    Raises:
        FileNotFoundError: `directory` has no index or exclusions table (the pass has not
            finished, or aborted).
    """
    index = cache.read_index(directory)
    excluded = cache.read_exclusions(directory)
    size = cache.read_params(directory)["params"]["size"]
    indexed = _series_ids(index)
    in_table = _series_ids(series_table)

    ok_without_array, mismatches = [], []
    ok = index[index["status"] == "ok"]
    for series_id, row in zip(_series_id_list(ok), ok.itertuples(index=False), strict=True):
        if not cache.array_path(directory, row.SeriesInstanceUID).is_file():
            ok_without_array.append(series_id)
            continue
        expected = (int(row.n_kept), size, size)
        try:
            array = cache.read_array(directory, row.SeriesInstanceUID)
        except (OSError, ValueError) as error:  # a truncated or foreign file
            mismatches.append((series_id, f"unreadable: {error}"))
            continue
        if array.shape != expected or array.dtype != np.uint8:
            mismatches.append((series_id, f"{array.shape} {array.dtype}, expected {expected} uint8"))

    failed = index[index["status"] == "failed"]
    failed_series = list(zip(_series_id_list(failed), failed["error"].astype(str), strict=True))
    return CacheReport(
        directory=directory,
        n_indexed=len(indexed),
        n_table=len(in_table),
        missing_series=sorted(in_table - indexed),
        extra_series=sorted(indexed - in_table),
        ok_without_array=sorted(ok_without_array),
        shape_mismatches=sorted(mismatches),
        statuses=_value_counts(index["status"]),
        exclusion_reasons=_value_counts(excluded["reason"]),
        # An index of no Series has only the key and status columns.
        order_keys=_value_counts(index["order_key"]) if "order_key" in index else {},
        failed_series=sorted(failed_series),
        odd_geometry={
            field.removeprefix("kept_").replace("_", " "): _slices_and_series(index, field)
            for field in ODD_GEOMETRY_FIELDS
        },
    )


def _series_id_list(frame: pd.DataFrame) -> list[SeriesId]:
    return list(frame[SERIES_KEY].itertuples(index=False, name=None))


def _series_ids(frame: pd.DataFrame) -> set[SeriesId]:
    return set(_series_id_list(frame))


def _slices_and_series(index: pd.DataFrame, column: str) -> tuple[int, int] | None:
    if column not in index:
        return None  # a Cache built before the record had the count
    counts = index[column].fillna(0)  # `failed` rows have no counts
    return int(counts.sum()), int((counts > 0).sum())


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.2%}" if whole else "n/a"


def _slices_in_series(counts: tuple[int, int] | None) -> str:
    return "not recorded" if counts is None else f"{counts[0]:,} in {counts[1]:,} Series"


def _value_counts(column: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in column.value_counts().items()}


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {v:,}" for k, v in counts.items()) or "none"


def _listed(ids: list[tuple[str, ...]], max_listed: int) -> list[str]:
    lines = ["  " + "/".join(i[:3]) + "".join(f": {x}" for x in i[3:]) for i in ids[:max_listed]]
    if len(ids) > max_listed:
        lines.append(f"  ... {len(ids) - max_listed} more")
    return lines


def head_commit(repo: Path) -> str | None:
    """HEAD of the git checkout at `repo`, or `None` where git or the checkout is absent."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()
