"""A training run: an experiment config in, a run directory with checkpoints, OOF and a report out.

Owns the run units of an experiment (one per fold x seed in the config), the training loop of a
unit, its clean stop and resume, and what it leaves behind. The run directory
(`checkpoints/<experiment id>/`) holds the merged config, the `STOP` file location, `report.json`
and `report.md` (macro AUC per unit, averaged, and per Finding). Each unit directory
(`fold<f>-seed<s>/`) holds `last.pt` (checkpoint dict of `.claude/rules/torch.md`, written
atomically at the end of every epoch and at a clean stop), `best.pt` (the epoch-end checkpoint with
the highest fold-validation macro AUC so far), `predictions/epoch-NNN.parquet` (fold-validation
probabilities per epoch), `oof.parquet` (the final epoch's, the unit's OOF) and `history.json`
(one segment per process that worked on the unit). A unit is finished when its history's last
segment ended `finished`; a rerun skips it and resumes any other from `last.pt`.

With `data.hold_out_labelled`, the Labelled Studies are neither trained nor validated on: every
epoch also predicts them (`predictions/external-epoch-NNN.parquet`), and a finished unit keeps the
`best` epoch's as `external.parquet`. The report's external check scores the mean over units of
those predictions per Labelled Study (or, without the switch, of their OOF) against the
annotations, after the config's Finding proxies (`rsna.train.proxies`); its seed spread gives,
for each fold trained under several seeds, the spread of their macro AUC (the noise floor).

A `STOP` file in the run directory, SIGINT or SIGTERM stops the run after the current optimizer
step: the unit saves `last.pt` with that step, records the segment as `stopped`, and
`run_experiment` returns `None`. A second SIGINT kills the process at once. The file is removed
when a run starts.

A unit trains on the Studies outside its fold that have some Training Target weight > 0 and
validates on those inside it; a Study whose weights are all 0 is never read. One optimizer step
sees `global_batch` Studies, shared out over the devices and split on each into micro-batches
(`batch_plan`) whose loss is normalised by the weight sum of the whole global batch, so the device
count and the micro-batch size never change the update. Several devices run as spawned DDP ranks:
the gradients of every rank are summed before each step, all ranks agree on a stop after the same
step, and rank 0 alone writes files and the progress log (a line about every 30 s: throughput,
data-wait share, GPU memory, CPU cores of the whole process tree). Loss, metric and input
preparation live in `rsna.train.loss`, `rsna.train.metrics` and `rsna.train.inputs`.
"""

import copy
import faulthandler
import json
import logging
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader

from rsna.config import Paths
from rsna.data.cache import read_index, resolve_version
from rsna.data.dataset import (
    AUGMENTATION_KEYS,
    Augmentation,
    StudyDataset,
    collate_studies,
    epoch_batches,
    rank_shard,
)
from rsna.data.tables import FINDINGS, assign_folds, labelled_studies, load_series_table, load_study_table
from rsna.data.targets import load_targets, trained_studies
from rsna.models.study_model import StudyModel, build_model
from rsna.preprocess.preprocessing_pass import head_commit
from rsna.preprocess.series_headers import HEADER_TABLE_FILE, read_table
from rsna.train.config import CONFIG_FILE, dump_config
from rsna.train.inputs import to_model_input
from rsna.train.loss import weighted_bce
from rsna.train.metrics import AucResult, macro_auc
from rsna.train.proxies import apply_proxies, finding_proxies
from rsna.train.seeding import seed_everything, seed_step, seed_worker

CHECKPOINT_FILE = "last.pt"
BEST_FILE = "best.pt"
HISTORY_FILE = "history.json"
OOF_FILE = "oof.parquet"
EXTERNAL_FILE = "external.parquet"
EXTERNAL_PREFIX = "external-"  # predictions/external-epoch-NNN.parquet
PREDICTIONS_DIR = "predictions"
REPORT_JSON = "report.json"
REPORT_MD = "report.md"
STOP_FILE = "STOP"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# Config sections that change no trained unit: a finished run may be reported again under new ones.
REPORT_ONLY_SECTIONS = ("predict",)
PROGRESS_SECONDS = 30.0
# Per rank. With 4 DataLoader workers (one thread each) per GPU, 3 GPUs take 15 cores (spec story
# 46); the main process only feeds the GPU, collating happens in the workers.
INTRA_OP_THREADS = 1
# GPU memory freed before compiled code runs, for inductor's autotuning (`_autotune_headroom`).
# 4 GiB covered ConvNeXt-T; ConvNeXt V2-T's GRN backward kernel overwrites more (013 smoke).
AUTOTUNE_HEADROOM_BYTES = 12 * 2**30
log = logging.getLogger(__name__)


class RunRefusedError(ValueError):
    """A rerun that would graft a different experiment, or different smoke overrides, onto a run."""


@dataclass(frozen=True)
class CodeState:
    """The code a segment ran: `commit` (HEAD; `None` without git), whether the tree was `dirty`."""

    commit: str | None
    dirty: bool | None


def code_state(repo: Path) -> CodeState:
    """HEAD of the git checkout at `repo` and whether it has uncommitted or untracked changes."""
    commit = head_commit(repo)
    if commit is None:
        return CodeState(None, None)
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    return CodeState(commit, bool(status.stdout.strip()) if status.returncode == 0 else None)


@dataclass(frozen=True)
class _Inputs:
    series_table: pd.DataFrame
    cache_index: pd.DataFrame
    cache_dir: Path
    targets: pd.DataFrame
    folds: pd.DataFrame
    headers: pd.DataFrame
    annotations: pd.DataFrame  # the Labelled Studies' 12 annotated values, indexed by Study


@dataclass(frozen=True)
class ExternalCheck:
    """The external check of an experiment on the Labelled Studies.

    `result` scores the mean over `units` run units of each Labelled Study's probabilities against
    its annotations, over `studies` Studies; `held_out` says whether the units held the Labelled
    Studies out (predictions of each unit's `best` model) or trained on them (their OOF).
    `proxies` (`rsna.train.proxies`) were applied to the mean before scoring.
    """

    result: AucResult
    held_out: bool
    studies: int
    units: int
    proxies: dict[str, str]


@dataclass(frozen=True)
class BatchPlan:
    """How a global batch is split over devices and forward passes.

    `per_rank` Studies per device, in micro-batches of `micro_batch` Studies, `accumulation` of
    them per optimizer step.
    """

    per_rank: int
    micro_batch: int
    accumulation: int


def batch_plan(global_batch: int, gpus: int, max_micro_batch: int | None = None) -> BatchPlan:
    """Split `global_batch` Studies over `gpus` devices, at most `max_micro_batch` per forward pass.

    The micro-batch is the largest divisor of `global_batch / gpus` not above the cap (default:
    no cap), and accumulation makes up the rest, so every device count trains the same.

    Raises:
        ValueError: `gpus` does not divide `global_batch`.
    """
    if gpus < 1 or global_batch % gpus:
        raise ValueError(f"{gpus} GPUs cannot share a global batch of {global_batch} Studies equally")
    per_rank = global_batch // gpus
    cap = min(per_rank, max_micro_batch or per_rank)
    micro_batch = max(d for d in range(1, cap + 1) if per_rank % d == 0)
    return BatchPlan(per_rank, micro_batch, per_rank // micro_batch)


@dataclass(frozen=True)
class _Rank:
    # One DDP rank, or the only process (world 1: every collective is the identity).
    index: int
    world: int
    device: torch.device

    @property
    def writer(self) -> bool:
        return self.index == 0

    def any_rank(self, flag: bool) -> bool:
        if self.world == 1:
            return flag
        value = torch.tensor([float(flag)], device=self.device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return bool(value.item())

    def sum_over_ranks(self, tensor: torch.Tensor) -> None:
        if self.world > 1:
            dist.all_reduce(tensor)

    def gather(self, array: np.ndarray) -> list[np.ndarray]:
        if self.world == 1:
            return [array]
        arrays: list = [None] * self.world
        dist.all_gather_object(arrays, array)
        return arrays

    def barrier(self) -> None:
        if self.world > 1:
            dist.barrier(device_ids=[self.device.index] if self.device.type == "cuda" else None)


@dataclass(frozen=True)
class _Job:
    # What every rank of a run needs; picklable, so spawned ranks receive it whole.
    cfg: dict
    run_dir: Path
    paths: Paths
    devices: list[torch.device]
    plan: BatchPlan
    limit: int | None
    epochs: int
    workers: int
    segment: dict  # recorded in each unit's history: code state, overrides, runtime flags
    log_file: Path | None
    cpu_root: int  # pid whose process tree the progress log measures


class _StopRequest:
    # Set by SIGINT / SIGTERM (`_stop_signals`) or by the STOP file, which only rank 0 reads;
    # polled at the same points on every rank, which agree on the answer.
    def __init__(self, stop_file: Path, rank: _Rank) -> None:
        self.stop_file, self.rank = stop_file, rank
        self.signal: str | None = None

    def __call__(self) -> bool:
        return self.rank.any_rank(self.signal is not None or (self.rank.writer and self.stop_file.exists()))

    @property
    def reason(self) -> str:
        return self.signal or (STOP_FILE if self.stop_file.exists() else "a signal to another rank")


def run_experiment(
    cfg: dict,
    run_dir: Path,
    paths: Paths,
    devices: list[torch.device],
    *,
    limit: int | None = None,
    epochs: int | None = None,
    workers: int = 0,
    max_micro_batch: int | None = None,
    code: CodeState | None = None,
    log_file: Path | None = None,
) -> dict | None:
    """Train every (fold, seed) unit of the merged config `cfg` into `run_dir`; return the report.

    Reads the tables, the Cache version (from RAM when its copy is complete,
    `rsna.data.cache.resolve_version`), the Training Target version and the Series header table
    (for the folds) from `paths`. Writes the merged config, each unit's files and the report
    (module docstring). Finished units are skipped and unfinished ones resumed from `last.pt`,
    mid-epoch at the saved step; a run whose units are all finished is only reported again, so a
    changed `predict` section (`REPORT_ONLY_SECTIONS`) re-scores it without training. `limit`
    keeps the first `limit` train and validation Studies (by UID) of each unit and `epochs`
    overrides the config's, for smoke tests.

    One device trains in this process. Several are data-parallel ranks spawned here, one per
    device (NCCL for CUDA with `NCCL_CUMEM_ENABLE=0`, note 001; gloo for CPU), `INTRA_OP_THREADS`
    torch threads each; a SIGINT or SIGTERM to this process writes the `STOP` file for them, and a
    second SIGINT kills them. `workers` DataLoader
    processes per device; `max_micro_batch` caps the Studies per forward pass (`batch_plan`).
    Neither changes the result. Overrides, runtime flags and `code` (default: the state of
    `paths.repo`) are recorded in each unit's history. `log_file`, when given, receives rank 0's
    log, progress lines included (appended).

    Returns:
        `experiment_report` of the units, or `None` when the run was stopped (module docstring).

    Raises:
        RunRefusedError: `run_dir` holds a merged config differing outside
            `REPORT_ONLY_SECTIONS`, or a unit started with different `limit` / `epochs`
            overrides; nothing is written.
        ValueError: the device count does not divide the global batch (`batch_plan`).
        FileNotFoundError, ValueError: a table, the Cache version, the Training Target version
            or the encoder weights are missing or malformed (from a spawned rank, wrapped in
            `torch.multiprocessing.ProcessRaisedException`).
    """
    plan = batch_plan(cfg["train"]["global_batch"], len(devices), max_micro_batch)
    finding_proxies(cfg)  # a bad proxy fails before the units train, not at the report
    overrides = {"limit": limit, "epochs": epochs}
    _check_resumable(cfg, run_dir, [unit_dir(run_dir, *unit) for unit in units(cfg)], overrides)
    code = code_state(paths.repo) if code is None else code
    (run_dir / STOP_FILE).unlink(missing_ok=True)
    dump_config(cfg, run_dir)
    job = _Job(
        cfg,
        run_dir,
        paths,
        devices,
        plan,
        limit,
        cfg["train"]["epochs"] if epochs is None else epochs,
        workers,
        segment={"commit": code.commit, "dirty": code.dirty, **overrides}
        | {"gpus": [str(d) for d in devices], "micro_batch": plan.micro_batch}
        | {"accumulation": plan.accumulation, "workers": workers},
        log_file=log_file,
        cpu_root=os.getpid(),
    )
    if len(devices) == 1:
        return _run_rank(job, _Rank(0, 1, devices[0]))
    return _launch(job)


def units(cfg: dict) -> list[tuple[int, int]]:
    """The run units `(fold, seed)` of the merged config `cfg`, in training order."""
    return [(fold, seed) for fold in cfg["folds"] for seed in cfg["seeds"]]


def _launch(job: _Job) -> dict | None:
    # Spawns one rank per device and waits for all of them; rank 0 sends back the result.
    context = torch.multiprocessing.get_context("spawn")
    results = context.SimpleQueue()
    init = f"tcp://127.0.0.1:{_free_port()}"
    with _forward_signals(job.run_dir / STOP_FILE) as children:
        ranks = torch.multiprocessing.start_processes(
            _rank_main, args=(job, init, results), nprocs=len(job.devices), join=False, start_method="spawn"
        )
        children.extend(process.pid for process in ranks.processes)
        while not ranks.join():
            pass
    return results.get()


def _rank_main(index: int, job: _Job, init: str, results: object) -> None:
    # The body of a spawned rank. Its own process group keeps a terminal's Ctrl-C away from it and
    # its DataLoader workers: the launcher handles that (`_forward_signals`).
    os.setpgrp()
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>`: stacks of a hang
    os.environ["NCCL_CUMEM_ENABLE"] = "0"  # NCCL fails at init under WSL2 without it (note 001)
    torch.set_num_threads(INTRA_OP_THREADS)
    logging.basicConfig(level=logging.INFO if index == 0 else logging.WARNING, format=LOG_FORMAT)
    device = job.devices[index]
    if device.type == "cuda":
        torch.cuda.set_device(device)
    backend = "nccl" if device.type == "cuda" else "gloo"
    dist.init_process_group(backend, init_method=init, rank=index, world_size=len(job.devices))
    try:
        report = _run_rank(job, _Rank(index, len(job.devices), device))
        if index == 0:
            results.put(report)
    except BaseException:
        # Exit at once: a normal exit would join DataLoader workers that ignore SIGTERM and hang,
        # leaving the other ranks in a collective until NCCL times out (10 min). The launcher
        # sees the exit code and stops the other ranks.
        log.exception("rank %d failed", index)
        logging.shutdown()
        os._exit(1)
    dist.destroy_process_group()


def _run_rank(job: _Job, rank: _Rank) -> dict | None:
    # Every unit on this rank; the report, or None when stopped. Only rank 0 writes.
    handler = _log_to(job.log_file) if rank.writer and job.log_file is not None else None
    try:
        stop = _StopRequest(job.run_dir / STOP_FILE, rank)
        scores = {}
        with _stop_signals(stop):
            inputs = _load_inputs(job.cfg, job.paths)
            for fold, seed in units(job.cfg):
                directory = unit_dir(job.run_dir, fold, seed)
                datasets = _datasets(job.cfg, inputs, fold, seed, job.limit)
                if _finished(directory):
                    log.info("fold %d seed %d: finished, skipped", fold, seed)
                    scores[fold, seed] = _score(directory, datasets.validation)
                    continue
                if stop():  # requested during the previous unit's last step or validation
                    log.info(
                        "stopped (%s) before fold %d seed %d; rerun the same command to resume",
                        stop.reason,
                        fold,
                        seed,
                    )
                    return None
                result = _train_unit(job, rank, directory, datasets, fold=fold, seed=seed, stop=stop)
                if result is None:
                    log.info("stopped; rerun the same command to resume")
                    return None
                scores[fold, seed] = result
        report = experiment_report(scores, _external_check(job, inputs))
        if rank.writer:
            (job.run_dir / REPORT_JSON).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
            (job.run_dir / REPORT_MD).write_text(_render(report), encoding="utf8")
        return report
    finally:
        if handler is not None:
            logging.getLogger().removeHandler(handler)
            handler.close()


def experiment_report(
    scores: dict[tuple[int, int], AucResult], external: ExternalCheck | None = None
) -> dict:
    """The experiment report of unit scores keyed by (fold, seed); JSON-ready (NaN is `None`).

    Keys: `units` (per unit, in key order: `fold`, `seed`, `macro_auc`, `skipped` Findings),
    `macro_auc_mean` (mean over units with a macro AUC), `per_finding` (mean over units that
    scored the Finding), `seed_spread` (per fold with a macro AUC under two or more seeds:
    `fold`, `seeds`, and the `macro_auc_` `mean`, sample `std`, `min` and `max` over them) and
    `external` (`None` without `external`, else `held_out`, `studies`, `units`, `proxies`,
    `macro_auc`, `per_finding`, `skipped`).
    """
    units = [
        {"fold": fold, "seed": seed, "macro_auc": _json(result.macro), "skipped": result.skipped}
        for (fold, seed), result in sorted(scores.items())
    ]
    per_finding = {
        finding: _json(_nanmean([result.per_finding[finding] for result in scores.values()]))
        for finding in FINDINGS
    }
    return {
        "units": units,
        "macro_auc_mean": _json(_nanmean([result.macro for result in scores.values()])),
        "per_finding": per_finding,
        "seed_spread": _seed_spread(scores),
        "external": None if external is None else _external_report(external),
    }


def _seed_spread(scores: dict[tuple[int, int], AucResult]) -> list[dict]:
    spread = []
    for fold in sorted({fold for fold, _ in scores}):
        by_seed = {
            seed: result.macro
            for (unit_fold, seed), result in sorted(scores.items())
            if unit_fold == fold and not math.isnan(result.macro)
        }
        if len(by_seed) < 2:
            continue
        aucs = np.array(list(by_seed.values()))
        spread.append(
            {
                "fold": fold,
                "seeds": list(by_seed),
                "macro_auc_mean": float(aucs.mean()),
                "macro_auc_std": float(aucs.std(ddof=1)),
                "macro_auc_min": float(aucs.min()),
                "macro_auc_max": float(aucs.max()),
            }
        )
    return spread


def _external_report(external: ExternalCheck) -> dict:
    result = external.result
    return {
        "held_out": external.held_out,
        "studies": external.studies,
        "units": external.units,
        "proxies": external.proxies,
        "macro_auc": _json(result.macro),
        "per_finding": {finding: _json(auc) for finding, auc in result.per_finding.items()},
        "skipped": result.skipped,
    }


def external_check(
    predictions: list[pd.DataFrame],
    annotations: pd.DataFrame,
    *,
    held_out: bool,
    proxies: dict[str, str] | None = None,
) -> ExternalCheck | None:
    """Score the mean over units of the Labelled Studies' probabilities against their annotations.

    `predictions` holds one table per run unit (`StudyInstanceUID` and a column per Finding);
    rows of Studies outside `annotations` (the 12 annotated 0/1 values, indexed by Study) are
    ignored. `proxies` (`rsna.train.proxies.finding_proxies`) apply to the mean, as in the
    Submission. `held_out` is recorded in the result. Returns `None` when no unit predicted a
    Labelled Study (e.g. a smoke run limited to Report-only ones).
    """
    rows = [table[table["StudyInstanceUID"].isin(annotations.index)] for table in predictions]
    probs = pd.concat(rows).groupby("StudyInstanceUID")[list(FINDINGS)].mean()
    if probs.empty:
        return None
    proxies = proxies or {}
    values = annotations.loc[probs.index, list(FINDINGS)].to_numpy()
    result = macro_auc(values, np.ones_like(values), apply_proxies(probs.to_numpy(), proxies))
    return ExternalCheck(result, held_out, studies=len(probs), units=len(predictions), proxies=proxies)


def _external_check(job: _Job, inputs: _Inputs) -> ExternalCheck | None:
    held_out = job.cfg["data"]["hold_out_labelled"]
    name = EXTERNAL_FILE if held_out else OOF_FILE
    predictions = [pd.read_parquet(unit_dir(job.run_dir, *unit) / name) for unit in units(job.cfg)]
    return external_check(
        predictions, inputs.annotations, held_out=held_out, proxies=finding_proxies(job.cfg)
    )


def _check_resumable(cfg: dict, run_dir: Path, unit_dirs: list[Path], overrides: dict) -> None:
    stored = run_dir / CONFIG_FILE
    if stored.exists():
        before = _training_part(yaml.safe_load(stored.read_text(encoding="utf8")))
        now = _training_part(yaml.safe_load(yaml.safe_dump(cfg, sort_keys=False)))
        if before != now:
            raise RunRefusedError(
                f"{run_dir} was started with a different merged config ({_diff(before, now)} differ); "
                "use a new experiment id, or remove the run directory to start over"
            )
    for unit_dir in unit_dirs:
        history = _read_history(unit_dir)
        started = {key: history[0][key] for key in overrides} if history else overrides
        if started != overrides:
            raise RunRefusedError(
                f"{unit_dir} was started with overrides {started}, not {overrides}: a smoke run and a "
                "full run never share a unit; remove the run directory of the smoke run first"
            )


def _training_part(cfg: dict) -> dict:
    return {key: value for key, value in cfg.items() if key not in REPORT_ONLY_SECTIONS}


def _diff(before: dict, now: dict, prefix: str = "") -> list[str]:
    # Dotted keys whose values differ between two merged configs.
    keys = []
    for key in sorted(set(before) | set(now), key=str):
        old, new = before.get(key), now.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            keys += _diff(old, new, f"{prefix}{key}.")
        elif old != new:
            keys.append(f"{prefix}{key}")
    return keys


def _load_inputs(cfg: dict, paths: Paths) -> _Inputs:
    study_table = load_study_table(paths.tables)
    series_table = load_series_table(paths.tables)
    cache_dir = resolve_version(paths.cache, paths.ram_cache, cfg["data"]["cache_version"])
    headers = read_table(paths.cache / HEADER_TABLE_FILE)
    labelled = study_table[study_table["StudyInstanceUID"].isin(labelled_studies(study_table))]
    return _Inputs(
        series_table=series_table[series_table["split"] == "train"],
        cache_index=read_index(cache_dir),
        cache_dir=cache_dir,
        targets=load_targets(paths.cache, cfg["data"]["targets"], study_table),
        folds=assign_folds(study_table, headers, cfg["cv_seed"]),
        headers=headers,
        annotations=labelled.set_index("StudyInstanceUID")[list(FINDINGS)].sort_index(),
    )


def unit_dir(run_dir: Path, fold: int, seed: int) -> Path:
    """The directory of run unit (`fold`, `seed`) inside the run directory `run_dir`."""
    return run_dir / f"fold{fold}-seed{seed}"


@dataclass(frozen=True)
class _Datasets:
    # A unit's Studies; only training augments. `external`: the held-out Labelled Studies, or None.
    train: StudyDataset
    validation: StudyDataset
    external: StudyDataset | None


def _datasets(cfg: dict, inputs: _Inputs, fold: int, seed: int, limit: int | None) -> _Datasets:
    held_out = inputs.annotations.index if cfg["data"]["hold_out_labelled"] else ()
    weighted = trained_studies(inputs.targets, held_out)
    in_fold = inputs.folds["fold"] == fold
    train = _dataset(
        cfg, inputs, inputs.folds.loc[~in_fold, "StudyInstanceUID"], weighted, limit, seed=seed, training=True
    )
    validation = _dataset(
        cfg, inputs, inputs.folds.loc[in_fold, "StudyInstanceUID"], weighted, limit, seed=seed, training=False
    )
    external = None
    if len(held_out):
        external = _dataset(cfg, inputs, pd.Series(held_out), set(held_out), limit, seed=seed, training=False)
    return _Datasets(train, validation, external)


def _train_unit(
    job: _Job,
    rank: _Rank,
    unit_dir: Path,
    datasets: _Datasets,
    *,
    fold: int,
    seed: int,
    stop: _StopRequest,
) -> AucResult | None:
    # The unit's result, or None when `stop` ended it early.
    train_cfg = job.cfg["train"]
    seed_everything(seed, train_cfg["deterministic"])
    train_ds, val_ds, external_ds = datasets.train, datasets.validation, datasets.external
    log.info("fold %d seed %d: %d train, %d validation Studies", fold, seed, len(train_ds), len(val_ds))
    epochs = job.epochs
    steps_per_epoch = math.ceil(len(train_ds) / train_cfg["global_batch"])
    unit = _Unit(job, unit_dir, rank, f"fold {fold} seed {seed}", steps_per_epoch=steps_per_epoch)
    first_epoch, first_step = unit.resume(steps_per_epoch)
    unit.share_parameters()
    if (first_epoch, first_step) != (0, 0):
        log.info(
            "fold %d seed %d: resuming at epoch %d step %d/%d",
            fold,
            seed,
            first_epoch,
            first_step,
            steps_per_epoch,
        )
    unit.begin(job.segment | {"start_epoch": first_epoch, "start_step": first_step})
    where = unit.where
    try:
        for epoch in range(first_epoch, epochs):
            start = time.monotonic()
            done = first_step if epoch == first_epoch else 0  # steps already taken in this epoch
            losses = _train_epoch(unit, train_ds, job, epoch=epoch, done=done, seed=seed, stop=stop)
            if losses is None:
                return None
            predictions = _predict_shared(
                unit.model, val_ds, epoch, job=job, rank=rank, autocast=unit.autocast
            )
            result = macro_auc(val_ds.targets, val_ds.weights, predictions)
            table = _prediction_table(predictions, val_ds, fold, seed)
            if external_ds is not None:
                external = _predict_shared(
                    unit.model, external_ds, epoch, job=job, rank=rank, autocast=unit.autocast
                )
                external = _prediction_table(external, external_ds, fold, seed)
            final = epoch == epochs - 1
            if rank.writer:
                _write_atomically(_predictions_file(unit_dir, epoch), _write_parquet, table)
                if external_ds is not None:
                    _write_atomically(
                        _predictions_file(unit_dir, epoch, EXTERNAL_PREFIX), _write_parquet, external
                    )
                if final:  # before the checkpoint that records the unit as finished
                    _write_atomically(unit_dir / OOF_FILE, _write_parquet, table)
            stopping = not final and stop()
            unit.end_epoch(epoch, steps_per_epoch, result.macro, final=final, stopping=stopping)
            log.info(
                "%s epoch %d: train loss %.4f, validation macro AUC %.4f (skipped: %s), %.0f s",
                where,
                epoch,
                float(np.mean(losses)) if losses else math.nan,
                result.macro,
                ", ".join(result.skipped) or "none",
                time.monotonic() - start,
            )
            if stopping:
                log.info("%s: stopped (%s) after epoch %d, saved", where, stop.reason, epoch)
                return None
        if external_ds is not None and rank.writer:  # before the history records the unit as finished
            best = _predictions_file(unit_dir, unit.best_epoch, EXTERNAL_PREFIX)
            _write_atomically(unit_dir / EXTERNAL_FILE, _write_parquet, pd.read_parquet(best))
    except BaseException:
        unit.end("crashed")
        raise
    unit.end("finished")
    rank.barrier()  # the OOF is on disk before any rank scores it or moves on
    return _score(unit_dir, val_ds)


def _train_epoch(
    unit: "_Unit", train_ds: StudyDataset, job: _Job, *, epoch: int, done: int, seed: int, stop: _StopRequest
) -> list[float] | None:
    # The losses of epoch `epoch`'s steps after the first `done`, or None when `stop` ended it.
    rank, global_batch = unit.rank, job.cfg["train"]["global_batch"]
    unit.model.train()
    _autotune_headroom(rank.device, job.cfg["model"]["compile"])
    batches = epoch_batches(len(train_ds), seed, epoch, global_batch, start_step=done)
    shards = [rank_shard(batch, rank.index, rank.world, global_batch) for batch in batches]
    # A rank past the end of a short last batch has no Studies in that step; it still takes part
    # in the gradient sum.
    began = time.monotonic()  # the first step's data wait includes starting the workers
    loader = iter(_loader(train_ds, [[(epoch, i) for i in s] for s in shards if s], job, rank.device))
    losses = []
    for step, (batch, shard) in enumerate(zip(batches, shards, strict=True), start=done + 1):
        seed_step(seed, epoch, step, rank.index)
        studies = next(loader) if shard else None
        waited = time.monotonic() - began
        losses.append(unit.train_step(studies, job.plan.micro_batch, float(train_ds.weights[batch].sum())))
        log.debug(
            "%s epoch %d step %d/%d: loss %.4f", unit.where, epoch, step, unit.steps_per_epoch, losses[-1]
        )
        if unit.progress is not None:
            unit.progress.step(
                epoch,
                step,
                loss=losses[-1],
                studies=len(batch),
                waited=waited,
                seconds=time.monotonic() - began,
            )
        if step < unit.steps_per_epoch and stop():
            unit.stop(epoch, step)
            log.info("%s: stopped (%s) at epoch %d step %d, saved", unit.where, stop.reason, epoch, step)
            return None
        began = time.monotonic()
    return losses


class _Unit:
    # Model, optimizer, scheduler and history of one unit on one rank; rank 0 writes its
    # checkpoints and history.
    def __init__(self, job: _Job, unit_dir: Path, rank: _Rank, where: str, *, steps_per_epoch: int) -> None:
        cfg, train_cfg = job.cfg, job.cfg["train"]
        self.cfg, self.unit_dir, self.rank, self.device = cfg, unit_dir, rank, rank.device
        self.where, self.steps_per_epoch = where, steps_per_epoch
        self.autocast = _autocast(self.device, train_cfg["bf16"])
        self.progress = _Progress(where, steps_per_epoch, self.device, job.cpu_root) if rank.writer else None
        self.model = build_model(cfg["model"], job.paths.weights).to(self.device)
        if cfg["model"]["compile"]:
            # Fixed encoder chunks give one batch shape; without them it changes every step.
            self.model.encoder.compile(dynamic=cfg["model"]["encoder_chunk"] is None)
        encoder = self.model.encoder.parameters()
        head = [p for n, p in self.model.named_parameters() if not n.startswith("encoder.")]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": encoder, "lr": train_cfg["lr_encoder"]},
                {"params": head, "lr": train_cfg["lr_head"]},
            ],
            weight_decay=train_cfg["weight_decay"],
        )
        schedule = _warmup_cosine(train_cfg["warmup_epochs"] * steps_per_epoch, job.epochs * steps_per_epoch)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        self.best_auc: float | None = None
        self.best_epoch: int | None = None
        self.history: list[dict] = _read_history(unit_dir)
        self.segment: dict = {}

    def resume(self, steps_per_epoch: int) -> tuple[int, int]:
        # Loads `last` and the `best` AUC if present; returns the (epoch, step) to continue at.
        if (self.unit_dir / BEST_FILE).exists():
            best = torch.load(self.unit_dir / BEST_FILE, map_location="cpu", mmap=True, weights_only=False)
            self.best_auc, self.best_epoch = best["cv_auc"], best["epoch"]
        if not (self.unit_dir / CHECKPOINT_FILE).exists():
            return 0, 0
        checkpoint = torch.load(self.unit_dir / CHECKPOINT_FILE, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        epoch, step = checkpoint["epoch"], checkpoint["step_in_epoch"]
        return (epoch + 1, 0) if step == steps_per_epoch else (epoch, step)

    def share_parameters(self) -> None:
        # Every rank starts from rank 0's parameters. The same seed and checkpoint should already
        # make them equal; this makes it a guarantee.
        if self.rank.world > 1:
            for tensor in self.model.state_dict().values():
                dist.broadcast(tensor, src=0)

    def begin(self, segment: dict) -> None:
        self.segment = {"start": _now(), "end": None, **segment, "ended": None}
        self.history.append(self.segment)
        self._write_history()

    def train_step(self, shard: dict | None, micro_batch: int, weight_sum: float) -> float:
        # One optimizer step over this rank's `shard` of a global batch whose Training Target
        # weights sum to `weight_sum` (None: no Studies here this step); returns the global
        # batch's loss.
        self.optimizer.zero_grad(set_to_none=True)
        normaliser = torch.tensor(weight_sum, device=self.device)
        loss_sum = 0.0
        for micro in _split(shard, micro_batch) if shard is not None else ():
            with self.autocast():
                logits = self.model(*_model_inputs(micro, self.device))
            targets, weights = micro["targets"].to(self.device), micro["weights"].to(self.device)
            loss = weighted_bce(logits, targets, weights, normaliser)
            loss.backward()
            loss_sum += loss.item()
        loss_sum = self._sum_gradients(loss_sum)
        self.optimizer.step()
        self.scheduler.step()
        return loss_sum

    def _sum_gradients(self, loss: float) -> float:
        # Sums every rank's gradients (and losses) in one all-reduce: each rank's loss is already
        # normalised by the global batch's weight sum, so the sum is the 1-device gradient.
        if self.rank.world == 1:
            return loss
        params = [p for p in self.model.parameters() if p.requires_grad]
        grads = [torch.zeros_like(p) if p.grad is None else p.grad for p in params]
        # A parameter no rank computed a gradient for keeps None, as on one device: AdamW skips it.
        had_grad = torch.tensor(
            [p.grad is not None for p in params], dtype=grads[0].dtype, device=self.device
        )
        flat = torch.cat(
            [g.reshape(-1) for g in grads] + [had_grad, torch.tensor([loss], device=self.device)]
        )
        self.rank.sum_over_ranks(flat)
        *summed, had_grad, loss_sum = flat.split([p.numel() for p in params] + [len(params), 1])
        for param, grad, any_grad in zip(params, summed, had_grad.tolist(), strict=True):
            param.grad = grad.view_as(param) if any_grad else None
        return float(loss_sum)

    def stop(self, epoch: int, step: int) -> None:
        # A mid-epoch clean stop: `last` holds the steps done so far and no validation AUC.
        self._mark("stopped")
        self._save(CHECKPOINT_FILE, epoch, step, math.nan)
        self._write_history()

    def end_epoch(self, epoch: int, steps: int, cv_auc: float, *, final: bool, stopping: bool) -> None:
        # The epoch-end checkpoint (`best` first, when this epoch beats it), marked as the segment's
        # end when the unit is finished or stopping here.
        if final or stopping:
            self._mark("finished" if final else "stopped")
        if self.best_auc is None or _better(cv_auc, self.best_auc):
            self.best_auc, self.best_epoch = cv_auc, epoch
            self._save(BEST_FILE, epoch, steps, cv_auc)
        self._save(CHECKPOINT_FILE, epoch, steps, cv_auc)
        if stopping:
            self._write_history()

    def end(self, how: str) -> None:
        self._mark(how)
        self._write_history()

    def _mark(self, how: str) -> None:
        self.segment["end"], self.segment["ended"] = _now(), how

    def _save(self, name: str, epoch: int, step: int, cv_auc: float) -> None:
        if not self.rank.writer:
            return
        checkpoint = {
            "epoch": epoch,
            "step_in_epoch": step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "cfg": self.cfg,
            "cv_auc": cv_auc,
            "history": copy.deepcopy(self.history),
        }
        _write_atomically(self.unit_dir / name, torch.save, checkpoint)

    def _write_history(self) -> None:
        if self.rank.writer:
            _write_atomically(self.unit_dir / HISTORY_FILE, _write_json, self.history)


def _score(unit_dir: Path, val_ds: StudyDataset) -> AucResult:
    # Macro AUC of the unit's OOF against the validation Training Targets.
    oof = pd.read_parquet(unit_dir / OOF_FILE).set_index("StudyInstanceUID").loc[val_ds.studies]
    return macro_auc(val_ds.targets, val_ds.weights, oof[list(FINDINGS)].to_numpy())


def _finished(unit_dir: Path) -> bool:
    history = _read_history(unit_dir)
    return bool(history) and history[-1]["ended"] == "finished" and (unit_dir / OOF_FILE).exists()


def _read_history(unit_dir: Path) -> list[dict]:
    # A segment that never recorded how it ended was killed (SIGKILL, power): it crashed.
    path = unit_dir / HISTORY_FILE
    history = json.loads(path.read_text(encoding="utf8")) if path.exists() else []
    return [segment | {"ended": segment["ended"] or "crashed"} for segment in history]


@contextmanager
def _stop_signals(stop: _StopRequest) -> Iterator[None]:
    # SIGINT and SIGTERM request a stop; a second SIGINT gets the default action (the process
    # dies). Handlers can only be installed from the main thread; elsewhere only STOP works.
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def request(signum: int, frame: object) -> None:
        stop.signal = signal.Signals(signum).name
        if signum == signal.SIGINT:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
        log.warning("%s: stopping after the current step; a second Ctrl-C kills at once", stop.signal)

    previous = {signum: signal.signal(signum, request) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@contextmanager
def _forward_signals(stop_file: Path) -> Iterator[list[int]]:
    # The launcher turns the first SIGINT or SIGTERM into the STOP file, which the ranks already
    # agree on, so a signal is honoured however early it comes; a second SIGINT kills the ranks
    # (pids added to the yielded list) and the launcher at once.
    children: list[int] = []

    def request(signum: int, frame: object) -> None:
        log.warning(
            "%s: stopping after the current step; a second Ctrl-C kills at once", signal.Signals(signum).name
        )
        stop_file.touch()
        signal.signal(signal.SIGINT, kill)

    def kill(signum: int, frame: object) -> None:
        for pid in children:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        signal.default_int_handler(signum, frame)

    previous = {signum: signal.signal(signum, request) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield children
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _log_to(log_file: Path) -> logging.Handler:
    # Rank 0's log records, from every logger, appended to `log_file`.
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_file, encoding="utf8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.getLogger().addHandler(handler)
    return handler


class _Progress:
    # Rank 0's progress line about every PROGRESS_SECONDS (spec story 67), the first at the first
    # step a process takes: means since the previous line, GPU memory peak of rank 0, CPU cores
    # of the whole process tree under `cpu_root` (launcher, ranks, DataLoader workers).
    def __init__(self, where: str, steps_per_epoch: int, device: torch.device, cpu_root: int) -> None:
        self.where, self.steps_per_epoch, self.device = where, steps_per_epoch, device
        self.root = psutil.Process(cpu_root)
        self.last: float | None = None
        self.cpu = _tree_cpu_seconds(self.root)
        self._reset()

    def _reset(self) -> None:
        self.losses: list[float] = []
        self.studies, self.waited, self.busy = 0, 0.0, 0.0

    def step(
        self, epoch: int, step: int, *, loss: float, studies: int, waited: float, seconds: float
    ) -> None:
        # `studies` in the global batch; `waited` of the step's `seconds` blocked on the loader.
        now = time.monotonic()
        self.losses.append(loss)
        self.studies += studies
        self.waited += waited
        self.busy += seconds
        if self.last is not None and now - self.last < PROGRESS_SECONDS:
            return
        elapsed = now - self.last if self.last is not None else self.busy
        cpu = _tree_cpu_seconds(self.root)
        memory = "n/a"
        if self.device.type == "cuda":
            memory = f"{torch.cuda.max_memory_allocated(self.device) / 2**30:.1f} GiB"
            torch.cuda.reset_peak_memory_stats(self.device)
        log.info(
            "progress %s epoch %d step %d/%d: loss %.4f, %.2f Studies/s, data wait %.0f %%, "
            "GPU memory %s peak, CPU %.1f cores",
            self.where,
            epoch,
            step,
            self.steps_per_epoch,
            float(np.mean(self.losses)),
            self.studies / elapsed,
            100 * self.waited / self.busy,
            memory,
            (cpu - self.cpu) / elapsed,
        )
        self.last, self.cpu = now, cpu
        self._reset()


def _tree_cpu_seconds(root: psutil.Process) -> float:
    # User + system time of `root` and its live descendants, plus that of the descendants they
    # have reaped (a DataLoader's workers end with every epoch).
    total = 0.0
    for process in [root, *root.children(recursive=True)]:
        try:
            times = process.cpu_times()
        except psutil.NoSuchProcess:
            continue
        total += times.user + times.system + times.children_user + times.children_system
    return total


def _autotune_headroom(device: torch.device, compiled: bool) -> None:
    # Inductor autotunes a compiled kernel at its first call. A tensor the kernel overwrites that
    # is larger than the device's peak minus current allocation is first saved to pinned host
    # memory, and WSL2 pins only ~1 GiB per process, so the copy fails with "CUDA error: out of
    # memory". Allocating and freeing a block raises the peak to at least the current allocation
    # plus the block, so the copies stay on the GPU; it needs that much free GPU memory for a
    # moment. Kernels first run in a process's first training step and first validation pass,
    # and the progress log resets the peak in between, so this runs before every epoch's steps
    # and every validation pass. The block goes back to the driver at once: kept in torch's cache
    # it is split by later allocations, and the next request of its full size fails.
    if compiled and device.type == "cuda":
        torch.empty(AUTOTUNE_HEADROOM_BYTES, dtype=torch.uint8, device=device)
        torch.cuda.empty_cache()


def _init_worker(worker_id: int) -> None:
    # Ctrl-C (and a SIGTERM sent to the process group) reaches the workers too; they leave the
    # stop to the main process, which finishes the current step with them.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    cv2.setNumThreads(1)  # parallelism comes from the worker processes (spec story 46)
    seed_worker(worker_id)


def _better(auc: float, best: float) -> bool:
    return auc > best or (math.isnan(best) and not math.isnan(auc))


def _predictions_file(unit_dir: Path, epoch: int, prefix: str = "") -> Path:
    return unit_dir / PREDICTIONS_DIR / f"{prefix}epoch-{epoch:03d}.parquet"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _dataset(
    cfg: dict,
    inputs: _Inputs,
    studies: pd.Series,
    weighted: set[str],
    limit: int | None,
    *,
    seed: int,
    training: bool,
) -> StudyDataset:
    chosen = sorted(set(studies) & weighted)[:limit]
    return StudyDataset(
        chosen,
        inputs.series_table,
        inputs.cache_index,
        inputs.cache_dir,
        inputs.targets,
        slices_per_series=cfg["data"]["slices_per_series"],
        max_series=cfg["data"]["max_series"],
        seed=seed,
        augment=Augmentation.from_config(cfg["augment"]) if training else None,
        headers=inputs.headers,
    )


def _loader(
    dataset: StudyDataset, batches: list[list[tuple[int, int]]], job: _Job, device: torch.device
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_studies,
        num_workers=job.workers,
        # A spawned rank's default start method is spawn: each worker would import torch afresh,
        # ~10 s apiece, at every epoch's loaders (measured, ticket 07). Training runs on Linux.
        multiprocessing_context="fork" if job.workers and sys.platform == "linux" else None,
        worker_init_fn=_init_worker,
        # No pinned memory: under WSL2 its pool is far smaller than RAM, and every epoch's loaders
        # leave buffers of new sizes in torch's host cache until a rank fails with "CUDA error:
        # out of memory" in the pin memory thread (3 GPUs, epoch 2, ticket 07). A step's ~50 MB
        # copies in milliseconds without it.
        pin_memory=False,
    )


def _model_inputs(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    augmentation = {key: batch[key].to(device) for key in AUGMENTATION_KEYS if key in batch} or None
    series = to_model_input(batch["series"].to(device), augmentation)
    return series, batch["series_type"].to(device), batch["series_mask"].to(device)


def _split(batch: dict, size: int) -> Iterator[dict]:
    for start in range(0, len(batch["study"]), size):
        yield {key: value[start : start + size] for key, value in batch.items()}


def _predict_shared(
    model: StudyModel, dataset: StudyDataset, epoch: int, *, job: _Job, rank: _Rank, autocast: Callable
) -> np.ndarray:
    # (len(dataset), 12) probabilities in dataset order, each rank predicting a contiguous part.
    part = np.array_split(np.arange(len(dataset)), rank.world)[rank.index].tolist()
    size = job.plan.micro_batch
    batches = [[(epoch, i) for i in part[start : start + size]] for start in range(0, len(part), size)]
    _autotune_headroom(rank.device, job.cfg["model"]["compile"])
    probs = _predict(model, _loader(dataset, batches, job, rank.device), rank.device, autocast)
    return np.concatenate(rank.gather(probs))


def _predict(model: StudyModel, loader: DataLoader, device: torch.device, autocast: Callable) -> np.ndarray:
    # (n_studies, 12) probabilities in loader order.
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            with autocast():
                logits = model(*_model_inputs(batch, device))
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros((0, len(FINDINGS)), np.float32)


def _prediction_table(probs: np.ndarray, dataset: StudyDataset, fold: int, seed: int) -> pd.DataFrame:
    table = pd.DataFrame({"StudyInstanceUID": dataset.studies, "fold": fold, "seed": seed})
    return pd.concat([table, pd.DataFrame(probs, columns=list(FINDINGS))], axis=1)


def _warmup_cosine(warmup_steps: int, total_steps: int) -> Callable[[int], float]:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return factor


def _autocast(device: torch.device, bf16: bool) -> Callable:
    return lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16)


def _write_atomically(path: Path, write: Callable[[object, Path], object], content: object) -> None:
    # A temporary name, then a rename: an interrupted write never leaves a whole-looking file.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(content, tmp)
    os.replace(tmp, path)


def _write_parquet(table: pd.DataFrame, path: Path) -> None:
    table.to_parquet(path, index=False)


def _write_json(content: object, path: Path) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf8")


def _nanmean(values: list[float]) -> float:
    scored = [v for v in values if not math.isnan(v)]
    return float(np.mean(scored)) if scored else math.nan


def _json(value: float) -> float | None:
    return None if math.isnan(value) else value


def _render(report: dict) -> str:
    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    lines = ["# Experiment report", "", "| fold | seed | macro AUC | skipped Findings |", "|---|---|---|---|"]
    lines += [
        f"| {u['fold']} | {u['seed']} | {number(u['macro_auc'])} | {', '.join(u['skipped']) or '-'} |"
        for u in report["units"]
    ]
    lines += ["", f"Mean macro AUC over units: {number(report['macro_auc_mean'])}", ""]
    lines += ["| Finding | AUC (mean over units) |", "|---|---|"]
    lines += [f"| {finding} | {number(auc)} |" for finding, auc in report["per_finding"].items()]
    if report["seed_spread"]:
        lines += ["", "| fold | seeds | macro AUC mean | std | min | max |", "|---|---|---|---|---|---|"]
        lines += [
            f"| {fold['fold']} | {', '.join(map(str, fold['seeds']))} | {number(fold['macro_auc_mean'])} | "
            f"{number(fold['macro_auc_std'])} | {number(fold['macro_auc_min'])} | "
            f"{number(fold['macro_auc_max'])} |"
            for fold in report["seed_spread"]
        ]
    external = report["external"]
    if external is not None:
        how = "held out, best models" if external["held_out"] else "trained on, OOF"
        studies, n_units = external["studies"], external["units"]
        lines += ["", f"## External check: {studies} Labelled Studies ({how}), mean of {n_units} units", ""]
        lines += [f"Macro AUC against the annotations: {number(external['macro_auc'])}", ""]
        proxied = [f"{finding}: predicted with {proxy}" for finding, proxy in external["proxies"].items()]
        lines += [*proxied, ""] if proxied else []
        lines += ["| Finding | AUC |", "|---|---|"]
        lines += [f"| {finding} | {number(auc)} |" for finding, auc in external["per_finding"].items()]
    return "\n".join(lines) + "\n"
