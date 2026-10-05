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

A `STOP` file in the run directory, SIGINT or SIGTERM stops the run after the current optimizer
step: the unit saves `last.pt` with that step, records the segment as `stopped`, and
`run_experiment` returns `None`. A second SIGINT kills the process at once. The file is removed
when a run starts.

A unit trains on the Studies outside its fold that have some Training Target weight > 0 and
validates on those inside it; a Study whose weights are all 0 is never read. One optimizer step
sees `global_batch` Studies, split into micro-batches whose loss is normalised by the weight sum
of the whole global batch, so the micro-batch size never changes the update. Loss, metric and
input preparation live in `rsna.train.loss`, `rsna.train.metrics` and `rsna.train.inputs`.
"""

import copy
import json
import logging
import math
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from rsna.config import Paths
from rsna.data.cache import read_index, resolve_version
from rsna.data.dataset import AUGMENTATION_KEYS, Augmentation, StudyDataset, collate_studies, epoch_order
from rsna.data.tables import FINDINGS, assign_folds, load_series_table, load_study_table
from rsna.data.targets import load_targets, trained_studies
from rsna.models.study_model import StudyModel, build_model
from rsna.preprocess.preprocessing_pass import head_commit
from rsna.preprocess.series_headers import HEADER_TABLE_FILE, read_table
from rsna.train.config import CONFIG_FILE, dump_config
from rsna.train.inputs import to_model_input
from rsna.train.loss import weighted_bce
from rsna.train.metrics import AucResult, macro_auc
from rsna.train.seeding import seed_everything, seed_step, seed_worker

CHECKPOINT_FILE = "last.pt"
BEST_FILE = "best.pt"
HISTORY_FILE = "history.json"
OOF_FILE = "oof.parquet"
PREDICTIONS_DIR = "predictions"
REPORT_JSON = "report.json"
REPORT_MD = "report.md"
STOP_FILE = "STOP"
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


class _StopRequest:
    # Set by SIGINT / SIGTERM (`_stop_signals`) or by the STOP file; polled after every step.
    def __init__(self, stop_file: Path) -> None:
        self.stop_file = stop_file
        self.signal: str | None = None

    def __call__(self) -> bool:
        return self.signal is not None or self.stop_file.exists()

    @property
    def reason(self) -> str:
        return self.signal or STOP_FILE


def run_experiment(
    cfg: dict,
    run_dir: Path,
    paths: Paths,
    device: torch.device,
    *,
    limit: int | None = None,
    epochs: int | None = None,
    workers: int = 0,
    max_micro_batch: int | None = None,
    code: CodeState | None = None,
) -> dict | None:
    """Train every (fold, seed) unit of the merged config `cfg` into `run_dir`; return the report.

    Reads the tables, the Cache version (from RAM when its copy is complete,
    `rsna.data.cache.resolve_version`), the Training Target version and the Series header table
    (for the folds) from `paths`. Writes the merged config, each unit's files and the report
    (module docstring). Finished units are skipped and unfinished ones resumed from `last.pt`,
    mid-epoch at the saved step. `limit` keeps the first `limit` train and validation Studies (by
    UID) of each unit and `epochs` overrides the config's, for smoke tests. `workers` DataLoader
    processes per loader; `max_micro_batch` caps the Studies per forward pass (default: the
    global batch). Neither changes the result. Overrides, runtime flags and `code` (default: the
    state of `paths.repo`) are recorded in each unit's history.

    Returns:
        `experiment_report` of the units, or `None` when the run was stopped (module docstring).

    Raises:
        RunRefusedError: `run_dir` holds a different merged config, or a unit started with
            different `limit` / `epochs` overrides; nothing is written.
        FileNotFoundError, ValueError: a table, the Cache version, the Training Target version
            or the encoder weights are missing or malformed.
    """
    units = [(fold, seed) for fold in cfg["folds"] for seed in cfg["seeds"]]
    overrides = {"limit": limit, "epochs": epochs}
    _check_resumable(cfg, run_dir, [_unit_dir(run_dir, *unit) for unit in units], overrides)
    code = code_state(paths.repo) if code is None else code
    inputs = _load_inputs(cfg, paths)
    stop = _StopRequest(run_dir / STOP_FILE)
    stop.stop_file.unlink(missing_ok=True)
    dump_config(cfg, run_dir)
    scores = {}
    with _stop_signals(stop):
        for fold, seed in units:
            unit_dir = _unit_dir(run_dir, fold, seed)
            datasets = _datasets(cfg, inputs, fold, seed, limit)
            if _finished(unit_dir):
                log.info("fold %d seed %d: finished, skipped", fold, seed)
                scores[fold, seed] = _score(unit_dir, datasets[1])
                continue
            if stop():  # requested during the previous unit's last step or validation
                log.info(
                    "stopped (%s) before fold %d seed %d; rerun the same command to resume",
                    stop.reason,
                    fold,
                    seed,
                )
                return None
            result = _train_unit(
                cfg,
                paths,
                unit_dir,
                device,
                datasets,
                fold=fold,
                seed=seed,
                epochs=cfg["train"]["epochs"] if epochs is None else epochs,
                workers=workers,
                max_micro_batch=max_micro_batch,
                segment={"commit": code.commit, "dirty": code.dirty, **overrides},
                stop=stop,
            )
            if result is None:
                log.info("stopped; rerun the same command to resume")
                return None
            scores[fold, seed] = result
    report = experiment_report(scores)
    (run_dir / REPORT_JSON).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    (run_dir / REPORT_MD).write_text(_render(report), encoding="utf8")
    return report


def experiment_report(scores: dict[tuple[int, int], AucResult]) -> dict:
    """The experiment report of unit scores keyed by (fold, seed); JSON-ready (NaN is `None`).

    Keys: `units` (per unit, in key order: `fold`, `seed`, `macro_auc`, `skipped` Findings),
    `macro_auc_mean` (mean over units with a macro AUC) and `per_finding` (mean over units that
    scored the Finding).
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
    }


def _check_resumable(cfg: dict, run_dir: Path, unit_dirs: list[Path], overrides: dict) -> None:
    stored = run_dir / CONFIG_FILE
    if stored.exists():
        before = yaml.safe_load(stored.read_text(encoding="utf8"))
        now = yaml.safe_load(yaml.safe_dump(cfg, sort_keys=False))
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
    return _Inputs(
        series_table=series_table[series_table["split"] == "train"],
        cache_index=read_index(cache_dir),
        cache_dir=cache_dir,
        targets=load_targets(paths.cache, cfg["data"]["targets"], study_table),
        folds=assign_folds(study_table, headers, cfg["cv_seed"]),
        headers=headers,
    )


def _unit_dir(run_dir: Path, fold: int, seed: int) -> Path:
    return run_dir / f"fold{fold}-seed{seed}"


def _datasets(
    cfg: dict, inputs: _Inputs, fold: int, seed: int, limit: int | None
) -> tuple[StudyDataset, StudyDataset]:
    # (train, validation) of the unit (fold, seed); only training augments.
    weighted = trained_studies(inputs.targets)
    in_fold = inputs.folds["fold"] == fold
    train = _dataset(
        cfg, inputs, inputs.folds.loc[~in_fold, "StudyInstanceUID"], weighted, limit, seed=seed, training=True
    )
    validation = _dataset(
        cfg, inputs, inputs.folds.loc[in_fold, "StudyInstanceUID"], weighted, limit, seed=seed, training=False
    )
    return train, validation


def _train_unit(
    cfg: dict,
    paths: Paths,
    unit_dir: Path,
    device: torch.device,
    datasets: tuple[StudyDataset, StudyDataset],
    *,
    fold: int,
    seed: int,
    epochs: int,
    workers: int,
    max_micro_batch: int | None,
    segment: dict,
    stop: _StopRequest,
) -> AucResult | None:
    # The unit's result, or None when `stop` ended it early. `segment` holds what the caller
    # records in the history (code state, overrides).
    train_cfg = cfg["train"]
    seed_everything(seed, train_cfg["deterministic"])
    train_ds, val_ds = datasets
    log.info("fold %d seed %d: %d train, %d validation Studies", fold, seed, len(train_ds), len(val_ds))
    global_batch = train_cfg["global_batch"]
    micro_batch = _micro_batch(global_batch, max_micro_batch or global_batch)
    steps_per_epoch = math.ceil(len(train_ds) / global_batch)
    unit = _Unit(cfg, paths, unit_dir, device, steps_per_epoch=steps_per_epoch, epochs=epochs)
    first_epoch, first_step = unit.resume(steps_per_epoch)
    if (first_epoch, first_step) != (0, 0):
        log.info(
            "fold %d seed %d: resuming at epoch %d step %d/%d",
            fold,
            seed,
            first_epoch,
            first_step,
            steps_per_epoch,
        )
    unit.begin(
        segment
        | {"gpus": [str(device)], "micro_batch": micro_batch, "workers": workers}
        | {"start_epoch": first_epoch, "start_step": first_step}
    )
    autocast = _autocast(device, train_cfg["bf16"])
    where = f"fold {fold} seed {seed}"
    try:
        for epoch in range(first_epoch, epochs):
            start = time.monotonic()
            unit.model.train()
            done = first_step if epoch == first_epoch else 0  # steps already taken in this epoch
            order = epoch_order(len(train_ds), seed, epoch)[done * global_batch :]
            keys = [(epoch, i) for i in order]
            loader = _loader(train_ds, keys, global_batch, workers=workers, device=device)
            losses = []
            for step, batch in enumerate(loader, start=done + 1):
                seed_step(seed, epoch, step)
                losses.append(unit.train_step(batch, micro_batch, autocast))
                log.debug(
                    "%s epoch %d step %d/%d: loss %.4f", where, epoch, step, steps_per_epoch, losses[-1]
                )
                if step < steps_per_epoch and stop():
                    unit.stop(epoch, step)
                    log.info("%s: stopped (%s) at epoch %d step %d, saved", where, stop.reason, epoch, step)
                    return None
            val_keys = [(epoch, i) for i in range(len(val_ds))]
            val_loader = _loader(val_ds, val_keys, micro_batch, workers=workers, device=device)
            predictions = _predict(unit.model, val_loader, device, autocast)
            result = macro_auc(val_ds.targets, val_ds.weights, predictions)
            table = _prediction_table(predictions, val_ds, fold, seed)
            _write_atomically(_predictions_file(unit_dir, epoch), _write_parquet, table)
            final = epoch == epochs - 1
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
    except BaseException:
        unit.end("crashed")
        raise
    unit.end("finished")
    return _score(unit_dir, val_ds)


class _Unit:
    # Model, optimizer, scheduler and history of one unit; writes its checkpoints and history.
    def __init__(
        self,
        cfg: dict,
        paths: Paths,
        unit_dir: Path,
        device: torch.device,
        *,
        steps_per_epoch: int,
        epochs: int,
    ) -> None:
        train_cfg = cfg["train"]
        self.cfg, self.unit_dir, self.device = cfg, unit_dir, device
        self.model = build_model(cfg["model"], paths.weights).to(device)
        if cfg["model"]["compile"]:
            self.model.encoder.compile(dynamic=True)
        encoder = self.model.encoder.parameters()
        head = [p for n, p in self.model.named_parameters() if not n.startswith("encoder.")]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": encoder, "lr": train_cfg["lr_encoder"]},
                {"params": head, "lr": train_cfg["lr_head"]},
            ],
            weight_decay=train_cfg["weight_decay"],
        )
        schedule = _warmup_cosine(train_cfg["warmup_epochs"] * steps_per_epoch, epochs * steps_per_epoch)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        self.best_auc: float | None = None
        self.history: list[dict] = _read_history(unit_dir)
        self.segment: dict = {}

    def resume(self, steps_per_epoch: int) -> tuple[int, int]:
        # Loads `last` and the `best` AUC if present; returns the (epoch, step) to continue at.
        if (self.unit_dir / BEST_FILE).exists():
            best = torch.load(self.unit_dir / BEST_FILE, map_location="cpu", mmap=True, weights_only=False)
            self.best_auc = best["cv_auc"]
        if not (self.unit_dir / CHECKPOINT_FILE).exists():
            return 0, 0
        checkpoint = torch.load(self.unit_dir / CHECKPOINT_FILE, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        epoch, step = checkpoint["epoch"], checkpoint["step_in_epoch"]
        return (epoch + 1, 0) if step == steps_per_epoch else (epoch, step)

    def begin(self, segment: dict) -> None:
        self.segment = {"start": _now(), "end": None, **segment, "ended": None}
        self.history.append(self.segment)
        self._write_history()

    def train_step(self, batch: dict, micro_batch: int, autocast: Callable) -> float:
        # One optimizer step over a global batch; returns its loss.
        self.optimizer.zero_grad(set_to_none=True)
        weight_sum = batch["weights"].sum().to(self.device)
        batch_loss = 0.0
        for micro in _split(batch, micro_batch):
            with autocast():
                logits = self.model(*_model_inputs(micro, self.device))
            targets, weights = micro["targets"].to(self.device), micro["weights"].to(self.device)
            loss = weighted_bce(logits, targets, weights, weight_sum)
            loss.backward()
            batch_loss += loss.item()
        self.optimizer.step()
        self.scheduler.step()
        return batch_loss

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
            self.best_auc = cv_auc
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


def _init_worker(worker_id: int) -> None:
    # Ctrl-C (and a SIGTERM sent to the process group) reaches the workers too; they leave the
    # stop to the main process, which finishes the current step with them.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    seed_worker(worker_id)


def _better(auc: float, best: float) -> bool:
    return auc > best or (math.isnan(best) and not math.isnan(auc))


def _predictions_file(unit_dir: Path, epoch: int) -> Path:
    return unit_dir / PREDICTIONS_DIR / f"epoch-{epoch:03d}.parquet"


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
    dataset: StudyDataset, keys: list[tuple[int, int]], batch_size: int, *, workers: int, device: torch.device
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=keys,
        collate_fn=collate_studies,
        num_workers=workers,
        worker_init_fn=_init_worker,
        pin_memory=device.type == "cuda",
    )


def _model_inputs(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    augmentation = {key: batch[key].to(device) for key in AUGMENTATION_KEYS if key in batch} or None
    series = to_model_input(batch["series"].to(device, non_blocking=True), augmentation)
    return series, batch["series_type"].to(device), batch["series_mask"].to(device)


def _split(batch: dict, size: int) -> Iterator[dict]:
    for start in range(0, len(batch["study"]), size):
        yield {key: value[start : start + size] for key, value in batch.items()}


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


def _micro_batch(global_batch: int, max_micro_batch: int) -> int:
    # The largest divisor of the global batch not above the cap.
    return max(d for d in range(1, min(global_batch, max_micro_batch) + 1) if global_batch % d == 0)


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
    return "\n".join(lines) + "\n"
