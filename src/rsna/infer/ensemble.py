"""The fold ensemble: the trained Study models as a `Predictor` for `rsna.infer.predict`.

Loads every run unit of a checkpoints dataset (`rsna.infer.bundle.build_checkpoints_bundle`: the
`best` model of each fold x seed) and predicts a Study as training evaluates one: the evaluation
Series choice and the uniform K Slice positions of `rsna.data.dataset`, no augmentation, the
uint8 -> float step of `rsna.train.inputs`. The folds' probabilities are averaged. On CUDA the
models run under fp16 autocast, since the Kaggle Runtime's T4 emulates bf16 (~50x slower,
`docs/research/models.md`); on the CPU in fp32. With several devices the models are shared out
round-robin and each device runs its models in its own thread: the model synchronises with the
host at every boolean mask, so one thread would leave all but one GPU idle. Decoding overlaps
with the models because `predict_submission` keeps its worker processes transforming the next
Series while a Study is predicted here.
"""

import json
import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsna.data.dataset import choose_series, resample_positions, series_type
from rsna.infer.bundle import CHECKPOINTS_MARKER
from rsna.infer.predict import SeriesInput
from rsna.models.study_model import StudyModel, build_model
from rsna.train.inputs import to_model_input

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Placed:
    index: int  # in the checkpoints marker's unit order
    model: StudyModel


class FoldEnsemble:
    """A `Predictor`: a Study's usable Series in, the mean of the units' 12 probabilities out.

    Build it with `load`. `cache_version` names the Cache version the models were trained on:
    test Series must go through the transform with that version's parameters (docs/adr/0008).
    `units` holds the checkpoints marker's entry per unit (`experiment`, `fold`, `seed`,
    `epoch`, `cv_auc`).
    """

    def __init__(
        self,
        models: list[StudyModel],
        devices: Sequence[torch.device],
        *,
        cache_version: str,
        slices_per_series: int,
        max_series: int,
        units: list[dict],
    ) -> None:
        self.cache_version = cache_version
        self.slices_per_series = slices_per_series
        self.max_series = max_series
        self.units = units
        self._n_models = len(models)
        self._placement: dict[torch.device, list[_Placed]] = {device: [] for device in devices}
        for index, model in enumerate(models):
            device = devices[index % len(devices)]
            self._placement[device].append(_Placed(index, model.to(device).eval()))
        self._placement = {device: placed for device, placed in self._placement.items() if placed}
        # One thread per device for good: cuDNN and cuBLAS state is per (thread, device), and each
        # new pairing costs ~8 s of warm-up (measured on the A5000s), so a shared pool that hands
        # a device to another thread pays it again.
        self._threads = (
            {device: ThreadPoolExecutor(1, f"ensemble-{device}") for device in self._placement}
            if len(self._placement) > 1
            else None
        )

    @classmethod
    def load(cls, folder: Path, devices: Sequence[torch.device]) -> "FoldEnsemble":
        """Every unit of the checkpoints dataset folder `folder`, shared out over `devices`.

        The models are built from their own configs without pretrained weights (the checkpoint
        holds them all) and without gradient checkpointing, and are not compiled.
        """
        marker = json.loads((folder / CHECKPOINTS_MARKER).read_text(encoding="utf8"))
        models = []
        for unit in marker["units"]:
            checkpoint = torch.load(folder / unit["file"], map_location="cpu", weights_only=True)
            model_cfg = checkpoint["cfg"]["model"] | {"pretrained": False, "grad_checkpointing": False}
            model = build_model(model_cfg, None)
            model.load_state_dict(checkpoint["model_state_dict"])
            models.append(model)
        log.info(
            "fold ensemble of %d units from %s on %s, Cache version %s",
            len(models), folder, [str(d) for d in devices], marker["cache_version"],
        )  # fmt: skip
        return cls(
            models,
            devices,
            cache_version=marker["cache_version"],
            slices_per_series=marker["data"]["slices_per_series"],
            max_series=marker["data"]["max_series"],
            units=marker["units"],
        )

    def __call__(self, study: str, series: list[SeriesInput]) -> list[float]:
        """The 12 probabilities of `study` (`FINDINGS` order), averaged over the units."""
        return self.unit_probabilities(series).mean(axis=0, dtype=np.float64).tolist()

    def unit_probabilities(self, series: list[SeriesInput]) -> np.ndarray:
        """float32 `(units, 12)`: each unit's probabilities for a Study, in `units` order.

        `series` are the Study's usable Series; each `descriptor` needs `Anatomical_Plane` and
        `Fluid_Sensitive`, each `array` is `(S, H, W)` uint8 from the transform.

        Raises:
            ValueError: `series` is empty, or a Series Descriptor has an unknown plane.
        """
        if not series:
            raise ValueError("a Study needs at least one usable Series")
        batch = self._batch(series)
        if self._threads is None:
            results = [_predict_on(device, placed, batch) for device, placed in self._placement.items()]
        else:
            futures = [
                self._threads[device].submit(_predict_on, device, placed, batch)
                for device, placed in self._placement.items()
            ]
            results = [future.result() for future in futures]
        probabilities = np.empty((self._n_models, results[0][0][1].shape[0]), np.float32)
        for index, values in (pair for result in results for pair in result):
            probabilities[index] = values
        return probabilities

    def _batch(self, series: list[SeriesInput]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # One Study as an evaluation batch: uint8 (1, N, K, H, W), types (1, N), mask (1, N).
        catalog = pd.DataFrame(
            {
                "SeriesInstanceUID": [s.series for s in series],
                "series_type": [
                    series_type(s.descriptor["Anatomical_Plane"], s.descriptor["Fluid_Sensitive"])
                    for s in series
                ],
                "n_kept": [s.array.shape[0] for s in series],
            }
        )
        chosen = choose_series(catalog, self.max_series)
        arrays = {s.series: s.array for s in series}
        stack = np.stack(
            [
                arrays[uid][resample_positions(n, self.slices_per_series)]
                for uid, n in zip(chosen["SeriesInstanceUID"], chosen["n_kept"], strict=True)
            ]
        )  # (N, K, H, W)
        types = torch.from_numpy(chosen["series_type"].to_numpy(np.int64))[None]
        return torch.from_numpy(stack)[None], types, torch.ones(types.shape, dtype=torch.bool)


def _predict_on(
    device: torch.device, placed: list[_Placed], batch: tuple[torch.Tensor, ...]
) -> list[tuple[int, np.ndarray]]:
    # (unit index, float32 (12,) probabilities) for each model on `device`.
    series, types, mask = (tensor.to(device) for tensor in batch)
    fp16 = device.type == "cuda"
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
        inputs = to_model_input(series)
        probabilities = [(p.index, torch.sigmoid(p.model(inputs, types, mask).float())[0]) for p in placed]
    return [(index, values.cpu().numpy()) for index, values in probabilities]
