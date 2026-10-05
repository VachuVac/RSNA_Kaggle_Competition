"""Prediction: the test tables and a Raw Data root in, the Submission table out.

The one path from test DICOM to a Submission; `notebooks/submission.ipynb` only wires it up.
Every test Series is listed from its directory (`rsna.data.raw.listed_slice_paths`; Kaggle has
no manifest) and passed through the shared transform (`rsna.data.transform`, docs/adr/0008) with
the parameters of the Cache version the model was trained on (`cache_transform_params`),
decoding every Slice so the Series percentiles equal the Cache's. Series run in spawned worker
processes, one Series per task; the predictor runs in this process once all Series of a Study
are back, while the workers go on transforming the next Series, so decoding overlaps with the
model. The predictor is pluggable (`Predictor`): `ConstantPredictor` or the fold ensemble
(`rsna.infer.ensemble`). A Series that is `empty`, `constant` or fails is left out and the Study
is predicted from the rest; a Study with no usable Series, or whose prediction fails or breaks
the contract, gets the fallback constant and the reason is logged, so one bad Study never
invalidates the Submission. Per-Study timing (decode, transform, model) is returned and logged
with totals.
"""

import logging
import multiprocessing
import os
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from rsna.data import cache
from rsna.data.raw import listed_slice_paths
from rsna.data.tables import FINDINGS
from rsna.data.transform import SeriesRecord, TransformParams, decode_series, transform_decoded

log = logging.getLogger(__name__)

SPLIT = "test"
STUDY_COLUMNS = (
    "StudyInstanceUID",
    "n_series",
    "n_usable",
    "n_slices",
    "decode_s",
    "transform_s",
    "model_s",
    "fallback_reason",
)
# Series in flight per worker: keeps every worker busy while the arrays held at once stay few.
TASKS_PER_WORKER = 4


@dataclass(frozen=True)
class SeriesInput:
    """One usable Series of a Study as the predictor sees it.

    `descriptor` is the Series' row of the test Series table (Series Descriptor columns
    included), `array` the transform's `(S, H, W)` uint8 output, `record` its `SeriesRecord`.
    """

    series: str
    descriptor: dict[str, object]
    array: np.ndarray
    record: SeriesRecord


# (StudyInstanceUID, its usable Series in Series table order) -> 12 probabilities in FINDINGS order.
Predictor = Callable[[str, list[SeriesInput]], Sequence[float]]


@dataclass(frozen=True)
class ConstantPredictor:
    """A `Predictor` that returns `values` (12, `FINDINGS` order) for every Study."""

    values: tuple[float, ...]

    @classmethod
    def from_prevalence(cls, prevalence: dict[str, float]) -> "ConstantPredictor":
        """From `{Finding: value}`, e.g. `rsna.data.tables.labelled_prevalence`."""
        return cls(tuple(prevalence[finding] for finding in FINDINGS))

    def __call__(self, study: str, series: list[SeriesInput]) -> tuple[float, ...]:
        """`values`, whatever the Study and its Series."""
        return self.values


@dataclass(frozen=True)
class PredictionResult:
    """What `predict_submission` produced.

    `submission` has `StudyInstanceUID` then `FINDINGS`, one row per test Study in test table
    order. `studies` has `STUDY_COLUMNS`, one row per test Study: Series in the Series table,
    usable Series, Slices listed, seconds spent decoding and transforming (summed over the
    Study's Series, in the workers) and in the predictor, and the fallback reason (empty when
    predicted). `wall_s` is the whole call's wall time.
    """

    submission: pd.DataFrame
    studies: pd.DataFrame
    wall_s: float


@dataclass(frozen=True)
class _Task:
    position: int  # in the Series table, so the predictor sees Series in table order
    study: str
    series: str
    raw: Path
    params: TransformParams


@dataclass(frozen=True)
class _SeriesResult:
    task: _Task
    array: np.ndarray | None
    record: SeriesRecord | None
    error: str | None
    n_slices: int
    decode_s: float
    transform_s: float

    @property
    def why_unusable(self) -> str:
        return self.error or self.record.status


def cache_transform_params(cache_version: Path) -> TransformParams:
    """The transform parameters a Cache version was built with, from its `params.json`.

    `cache_version` is the Cache version directory, or a bundled copy holding its
    `params.json`; pass the result to `predict_submission` so test inputs equal training inputs
    (docs/adr/0008).
    """
    return TransformParams(**cache.read_params(cache_version)["params"])


def predict_submission(
    studies: pd.DataFrame,
    series: pd.DataFrame,
    raw: Path,
    params: TransformParams,
    *,
    predictor: Predictor,
    fallback: Sequence[float],
    workers: int | None = None,
) -> PredictionResult:
    """Predict every test Study from its DICOM; never loses a Study.

    `studies` is the test Study table (`StudyInstanceUID`, e.g. `load_test_study_table`);
    `series` holds the test Series (`StudyInstanceUID`, `SeriesInstanceUID` and the Series
    Descriptor columns; a `split` column is ignored). Slices are read from
    `<raw>/test_series/<Study>/<Series>/`, transformed with `params` (those of the Cache version
    the model was trained on), and the predictor is called once per Study with its usable (`ok`)
    Series. `fallback` (12 values in [0, 1], `FINDINGS` order) is the row of a Study with no
    usable Series or whose predictor raises or returns anything but 12 values in [0, 1]. Series
    are transformed in `workers` spawned processes (default: one per CPU; OpenCV held to one
    thread each), or in this process when `workers` is 1; the result does not depend on it. A
    worker process that dies loses only the Series it was transforming. Series of Studies absent
    from `studies` are ignored. Logs one line per Study, a warning per fallback and totals.

    Raises:
        ValueError: `fallback` is not 12 values in [0, 1].
    """
    started = perf_counter()
    fallback_row = _probabilities(fallback, "fallback")
    order = list(studies["StudyInstanceUID"])
    wanted = set(order)
    descriptors: dict[str, list[dict]] = defaultdict(list)
    for row in series.drop(columns="split", errors="ignore").to_dict("records"):
        if row["StudyInstanceUID"] in wanted:
            descriptors[row["StudyInstanceUID"]].append(row)
    if ignored := len(series) - sum(map(len, descriptors.values())):
        log.warning("%d Series belong to no test Study and are ignored", ignored)
    tasks = [
        _Task(i, study, row["SeriesInstanceUID"], raw, params)
        for study in order
        for i, row in enumerate(descriptors[study])
    ]

    predictions: dict[str, list[float]] = {}
    timings: dict[str, dict] = {}

    def finish(study: str, results: list[_SeriesResult]) -> None:
        predictions[study], timings[study] = _predict_study(
            study, results, descriptors[study], predictor, fallback_row
        )

    pending: dict[str, list[_SeriesResult]] = defaultdict(list)
    for study in order:
        if not descriptors[study]:
            finish(study, [])
    for result in _run(tasks, workers or os.cpu_count() or 1):
        study = result.task.study
        pending[study].append(result)
        if len(pending[study]) == len(descriptors[study]):
            finish(study, sorted(pending.pop(study), key=lambda r: r.task.position))

    submission = pd.DataFrame(
        [[study, *predictions[study]] for study in order], columns=["StudyInstanceUID", *FINDINGS]
    )
    study_log = pd.DataFrame(
        [{"StudyInstanceUID": study, **timings[study]} for study in order], columns=list(STUDY_COLUMNS)
    )
    wall_s = perf_counter() - started
    _log_totals(study_log, wall_s)
    return PredictionResult(submission, study_log, wall_s)


def _predict_study(
    study: str,
    results: list[_SeriesResult],
    descriptors: list[dict],
    predictor: Predictor,
    fallback: list[float],
) -> tuple[list[float], dict]:
    for r in results:
        if r.array is None:
            log.info("%s/%s not usable: %s", study, r.task.series, r.why_unusable)
    usable = [
        SeriesInput(r.task.series, descriptors[r.task.position], r.array, r.record)
        for r in results
        if r.array is not None
    ]
    model_s = 0.0
    reason = ""
    if not results:
        reason = "no Series in the Series table"
    elif not usable:
        reason = "no usable Series (" + "; ".join(
            f"{r.task.series}: {r.why_unusable}" for r in results
        ) + ")"  # fmt: skip
    else:
        start = perf_counter()
        try:
            values = _probabilities(predictor(study, usable), "prediction")
        # Any predictor failure costs this Study its prediction, never the Submission.
        except Exception as error:
            log.exception("predictor failed on %s", study)
            reason = f"predictor failed: {type(error).__name__}: {error}"
        model_s = perf_counter() - start
    timing = {
        "n_series": len(descriptors),
        "n_usable": len(usable),
        "n_slices": sum(r.n_slices for r in results),
        "decode_s": sum(r.decode_s for r in results),
        "transform_s": sum(r.transform_s for r in results),
        "model_s": model_s,
        "fallback_reason": reason,
    }
    if reason:
        log.warning("%s gets the fallback: %s", study, reason)
        values = fallback
    log.info(
        "%s: %d/%d Series usable, %d Slices, decode %.2f s, transform %.2f s, model %.2f s",
        study, timing["n_usable"], timing["n_series"], timing["n_slices"],
        timing["decode_s"], timing["transform_s"], model_s,
    )  # fmt: skip
    return values, timing


def _probabilities(values: Sequence[float], what: str) -> list[float]:
    array = np.asarray(values, dtype=float)
    if array.shape != (len(FINDINGS),) or not ((array >= 0.0) & (array <= 1.0)).all():
        raise ValueError(f"{what} must be {len(FINDINGS)} values in [0, 1], got {values!r}")
    return array.tolist()


def _run(tasks: list[_Task], workers: int) -> Iterator[_SeriesResult]:
    if workers <= 1:
        yield from map(_transform, tasks)
        return
    queued = deque(tasks)
    while queued:
        # A worker that dies (a native decoder crash, an OOM kill) breaks the whole pool and
        # every Series in flight; rerunning those one per process loses only the culprit.
        in_flight = yield from _run_pool(queued, workers)
        for task in in_flight:
            yield _run_isolated(task)


def _run_pool(queued: deque[_Task], workers: int) -> Generator[_SeriesResult, None, list[_Task]]:
    pool = _pool(workers)
    running: dict[Future, _Task] = {}
    try:
        while queued or running:
            while queued and len(running) < workers * TASKS_PER_WORKER:
                task = queued.popleft()
                running[pool.submit(_transform, task)] = task
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    result = future.result()
                except BrokenProcessPool:
                    log.error("a worker process died; rerunning %d Series one by one", len(running))
                    return list(running.values())
                del running[future]
                yield result
        return []
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _run_isolated(task: _Task) -> _SeriesResult:
    pool = _pool(1)
    try:
        return pool.submit(_transform, task).result()
    except BrokenProcessPool:
        log.error("%s/%s killed its worker process", task.study, task.series)
        return _SeriesResult(task, None, None, "worker process died", 0, 0.0, 0.0)
    finally:
        pool.shutdown(wait=True)


def _pool(workers: int) -> ProcessPoolExecutor:
    # spawn: forking a process that holds CUDA or many threads (the model, later) is unsafe.
    context = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(workers, mp_context=context, initializer=_one_opencv_thread)


def _one_opencv_thread() -> None:
    cv2.setNumThreads(1)  # parallelism comes from the worker processes


def _transform(task: _Task) -> _SeriesResult:
    n_slices = 0
    times = {"decode": 0.0, "transform": 0.0}  # s; a failure is booked to the phase it hit
    try:
        paths = listed_slice_paths(task.raw, SPLIT, task.study, task.series)
        n_slices = len(paths)
        start = perf_counter()
        phase = "decode"
        decoded = decode_series(paths)
        times["decode"] = perf_counter() - start
        start = perf_counter()
        phase = "transform"
        array, record = transform_decoded(decoded, task.params)
        times["transform"] = perf_counter() - start
    # Any failure loses this Series only; the Study is predicted from the rest or falls back.
    except Exception as error:
        log.exception("%s/%s failed", task.study, task.series)
        if n_slices:
            times[phase] = perf_counter() - start
        message = f"{type(error).__name__}: {error}"
        return _SeriesResult(task, None, None, message, n_slices, times["decode"], times["transform"])
    return _SeriesResult(task, array, record, None, n_slices, times["decode"], times["transform"])


def _log_totals(study_log: pd.DataFrame, wall_s: float) -> None:
    n_slices = int(study_log["n_slices"].sum())
    decode_s = float(study_log["decode_s"].sum())
    log.info(
        "%d Studies (%d fallback), %d Series (%d usable), %d Slices in %.1f s wall; worker seconds: "
        "decode %.1f (%.1f ms per Slice), transform %.1f; model %.1f s",
        len(study_log), int((study_log["fallback_reason"] != "").sum()),
        int(study_log["n_series"].sum()), int(study_log["n_usable"].sum()), n_slices, wall_s,
        decode_s, 1000 * decode_s / max(n_slices, 1), float(study_log["transform_s"].sum()),
        float(study_log["model_s"].sum()),
    )  # fmt: skip
