"""A training run: an experiment config in, a run directory with checkpoints, OOF and a report out.

Owns the run units of an experiment (one per fold x seed in the config), the training loop of a
unit and what it leaves behind. The run directory (`checkpoints/<experiment id>/`) holds the
merged config, `report.json` and `report.md` (macro AUC per unit, averaged, and per Finding);
each unit directory (`fold<f>-seed<s>/`) holds `last.pt` (checkpoint dict of
`.claude/rules/torch.md`, written atomically at the end of every epoch),
`predictions/epoch-NNN.parquet` (fold-validation probabilities per epoch) and `oof.parquet` (the
final epoch's, the unit's OOF).

A unit trains on the Studies outside its fold that have some Training Target weight > 0 and
validates on those inside it; a Study whose weights are all 0 is never read. One optimizer step
sees `global_batch` Studies, split into micro-batches whose loss is normalised by the weight sum
of the whole global batch, so the micro-batch size never changes the update. Loss, metric and
input preparation live in `rsna.train.loss`, `rsna.train.metrics` and `rsna.train.inputs`.
"""

import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from rsna.config import Paths
from rsna.data.cache import read_index, resolve_version
from rsna.data.dataset import StudyDataset, collate_studies, epoch_order
from rsna.data.tables import FINDINGS, assign_folds, load_series_table, load_study_table
from rsna.data.targets import load_targets, trained_studies
from rsna.models.study_model import StudyModel, build_model
from rsna.preprocess.series_headers import HEADER_TABLE_FILE, read_table
from rsna.train.config import dump_config
from rsna.train.inputs import to_model_input
from rsna.train.loss import weighted_bce
from rsna.train.metrics import AucResult, macro_auc
from rsna.train.seeding import seed_everything, seed_worker

CHECKPOINT_FILE = "last.pt"
OOF_FILE = "oof.parquet"
PREDICTIONS_DIR = "predictions"
REPORT_JSON = "report.json"
REPORT_MD = "report.md"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Inputs:
    series_table: pd.DataFrame
    cache_index: pd.DataFrame
    cache_dir: Path
    targets: pd.DataFrame
    folds: pd.DataFrame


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
) -> dict:
    """Train every (fold, seed) unit of the merged config `cfg` into `run_dir`; return the report.

    Reads the tables, the Cache version (from RAM when its copy is complete,
    `rsna.data.cache.resolve_version`), the Training Target version and the Series header table
    (for the folds) from `paths`. Writes the merged config, each unit's files and the report
    (module docstring). `limit` keeps the first `limit` train and validation Studies (by UID) of
    each unit and `epochs` overrides the config's, for smoke tests. `workers` DataLoader
    processes per loader; `max_micro_batch` caps the Studies per forward pass (default: the
    global batch). Neither changes the result. Units already in `run_dir` are trained again.

    Returns:
        `experiment_report` of the units.

    Raises:
        FileNotFoundError, ValueError: a table, the Cache version, the Training Target version
            or the encoder weights are missing or malformed.
    """
    inputs = _load_inputs(cfg, paths)
    dump_config(cfg, run_dir)
    scores = {}
    for fold in cfg["folds"]:
        for seed in cfg["seeds"]:
            unit_dir = run_dir / f"fold{fold}-seed{seed}"
            scores[fold, seed] = _train_unit(
                cfg,
                inputs,
                paths,
                unit_dir,
                device,
                fold=fold,
                seed=seed,
                limit=limit,
                epochs=cfg["train"]["epochs"] if epochs is None else epochs,
                workers=workers,
                max_micro_batch=max_micro_batch,
            )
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
    )


def _train_unit(
    cfg: dict,
    inputs: _Inputs,
    paths: Paths,
    unit_dir: Path,
    device: torch.device,
    *,
    fold: int,
    seed: int,
    limit: int | None,
    epochs: int,
    workers: int,
    max_micro_batch: int | None,
) -> AucResult:
    train_cfg = cfg["train"]
    seed_everything(seed, train_cfg["deterministic"])
    weighted = trained_studies(inputs.targets)
    in_fold = inputs.folds["fold"] == fold
    train_ds = _dataset(cfg, inputs, inputs.folds.loc[~in_fold, "StudyInstanceUID"], weighted, limit)
    val_ds = _dataset(cfg, inputs, inputs.folds.loc[in_fold, "StudyInstanceUID"], weighted, limit)
    log.info("fold %d seed %d: %d train, %d validation Studies", fold, seed, len(train_ds), len(val_ds))

    model = build_model(cfg["model"], paths.weights).to(device)
    if cfg["model"]["compile"]:
        model.encoder.compile(dynamic=True)
    global_batch = train_cfg["global_batch"]
    micro_batch = _micro_batch(global_batch, max_micro_batch or global_batch)
    steps_per_epoch = math.ceil(len(train_ds) / global_batch)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": train_cfg["lr_encoder"]},
            {
                "params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
                "lr": train_cfg["lr_head"],
            },
        ],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _warmup_cosine(train_cfg["warmup_epochs"] * steps_per_epoch, epochs * steps_per_epoch)
    )
    autocast = _autocast(device, train_cfg["bf16"])

    for epoch in range(epochs):
        start = time.monotonic()
        model.train()
        losses = []
        keys = [(epoch, i) for i in epoch_order(len(train_ds), seed, epoch)]
        for batch in _loader(train_ds, keys, global_batch, workers=workers, device=device):
            optimizer.zero_grad(set_to_none=True)
            weight_sum = batch["weights"].sum().to(device)
            batch_loss = 0.0
            for micro in _split(batch, micro_batch):
                with autocast():
                    logits = model(*_model_inputs(micro, device))
                loss = weighted_bce(
                    logits, micro["targets"].to(device), micro["weights"].to(device), weight_sum
                )
                loss.backward()
                batch_loss += loss.item()
            optimizer.step()
            scheduler.step()
            losses.append(batch_loss)
        val_keys = [(epoch, i) for i in range(len(val_ds))]
        val_loader = _loader(val_ds, val_keys, micro_batch, workers=workers, device=device)
        predictions = _predict(model, val_loader, device, autocast)
        result = _score(predictions, val_ds)
        _save_checkpoint(
            unit_dir / CHECKPOINT_FILE,
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "cfg": cfg,
                "cv_auc": result.macro,
            },
        )
        _write_table(
            _prediction_table(predictions, val_ds, fold, seed),
            unit_dir / PREDICTIONS_DIR / f"epoch-{epoch:03d}.parquet",
        )
        log.info(
            "fold %d seed %d epoch %d: train loss %.4f, validation macro AUC %.4f "
            "(%d Findings skipped), %.0f s",
            fold,
            seed,
            epoch,
            float(np.mean(losses)) if losses else math.nan,
            result.macro,
            len(result.skipped),
            time.monotonic() - start,
        )
    _write_table(_prediction_table(predictions, val_ds, fold, seed), unit_dir / OOF_FILE)
    return result


def _dataset(
    cfg: dict, inputs: _Inputs, studies: pd.Series, weighted: set[str], limit: int | None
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
        worker_init_fn=seed_worker,
        pin_memory=device.type == "cuda",
    )


def _model_inputs(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    series = to_model_input(batch["series"].to(device, non_blocking=True))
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


def _score(probs: np.ndarray, dataset: StudyDataset) -> AucResult:
    return macro_auc(dataset.targets, dataset.weights, probs)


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


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    # A temporary name, then a rename: an interrupted save never leaves a whole-looking checkpoint.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


def _write_table(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_parquet(tmp, index=False)
    os.replace(tmp, path)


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
