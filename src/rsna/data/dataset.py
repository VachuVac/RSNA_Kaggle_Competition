"""Study-level training data: which Series and Slices of a Study a model sees, as uint8.

Owns the Study Dataset, its collate function and the determinism contract of training: the
epoch order comes from (seed, epoch) (`epoch_order`) and every random draw for a Study from a
generator seeded by (seed, epoch, Study) (`study_generator`), so the number of GPUs, the
micro-batch size and the DataLoader workers never change what a Study looks like. A Study
contributes at most `max_series` of its Series whose Cache status is `ok`, chosen one per
Series Descriptor type first (`series_type`), each resampled uniformly to K Slices and returned
memory-mapped from the Cache version as uint8 `(N, K, H, W)` (docs/adr/0009). Conversion to
float happens on the GPU in `rsna.train.inputs`. Torch-free at module level (CLAUDE.md, Prep Env).
"""

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.cache import read_array
from rsna.data.tables import FINDINGS, PLANES
from rsna.data.targets import WEIGHT_COLUMNS

SERIES_TYPES = len(PLANES) * 2  # Anatomical_Plane x Fluid_Sensitive
MAX_SERIES = 8
SLICES_PER_SERIES = 24
log = logging.getLogger(__name__)


def series_type(plane: str, fluid_sensitive: int | bool) -> int:
    """The Series Descriptor type in [0, `SERIES_TYPES`): plane index (`PLANES`) x 2 + fluid flag.

    `Fat_Suppression` is not used: it equals `Fluid_Sensitive` on every train Series (note 000).

    Raises:
        ValueError: `plane` is not one of `PLANES`.
    """
    if plane not in PLANES:
        raise ValueError(f"Anatomical_Plane {plane!r} is not one of {PLANES}")
    return PLANES.index(plane) * 2 + int(fluid_sensitive)


def epoch_order(n_studies: int, seed: int, epoch: int) -> list[int]:
    """The order in which epoch `epoch` visits Studies `0 .. n_studies - 1`: a permutation.

    Fixed by (`seed`, `epoch`) alone, whatever the process or worker draws it.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return rng.permutation(n_studies).tolist()


def study_generator(seed: int, epoch: int, study: str) -> np.random.Generator:
    """The generator every random draw for `study` in epoch `epoch` comes from.

    Seeded by (`seed`, `epoch`, a stable hash of the Study UID), never by process state, so a
    Study draws the same in any worker, rank or rerun.
    """
    study_key = int.from_bytes(hashlib.sha256(study.encode("utf8")).digest()[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, study_key]))


class StudyDataset:
    """Map-style Dataset of Studies; an item key is `(epoch, index)` into `studies`.

    `series_table` is `rsna.data.tables.load_series_table`'s table (the Series Descriptor
    columns are read); `cache_index` the Cache version's index (`StudyInstanceUID`,
    `SeriesInstanceUID`, `status`, `n_kept`), whose arrays are memory-mapped from `cache_dir`;
    `targets` a Training Target table (`rsna.data.targets`) holding every Study. Studies without
    an `ok` Series are dropped with a warning; `studies` holds the rest, in the given order, and
    `targets` and `weights` their Training Targets, float32 `(len(studies), 12)`.

    An item is a dict: `study` (UID), `series_ids` (chosen Series, in order), `series` uint8
    `(N, K, H, W)` with N <= `max_series` and K = `slices_per_series`, `series_type` int64
    `(N,)`, `targets` and `weights` float32 `(12,)` in `FINDINGS` order. The epoch in the key
    seeds the Study's draws (`study_generator`); the choice made here draws nothing yet.
    """

    def __init__(
        self,
        studies: Sequence[str],
        series_table: pd.DataFrame,
        cache_index: pd.DataFrame,
        cache_dir: Path,
        targets: pd.DataFrame,
        *,
        slices_per_series: int = SLICES_PER_SERIES,
        max_series: int = MAX_SERIES,
    ) -> None:
        self.cache_dir = cache_dir
        self.slices_per_series = slices_per_series
        self.max_series = max_series
        catalog = _ok_series(series_table, cache_index)
        chosen = {
            study: _choose_series(group, max_series)
            for study, group in catalog[catalog["StudyInstanceUID"].isin(set(studies))].groupby(
                "StudyInstanceUID"
            )
        }
        dropped = [s for s in studies if s not in chosen]
        if dropped:
            log.warning("%d Studies have no ok Series and are left out, e.g. %s", len(dropped), dropped[:3])
        self.studies = [s for s in studies if s in chosen]
        self._chosen = chosen
        rows = targets.set_index("StudyInstanceUID").loc[self.studies]
        self.targets = rows[list(FINDINGS)].to_numpy(np.float32)
        self.weights = rows[list(WEIGHT_COLUMNS)].to_numpy(np.float32)

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, key: tuple[int, int]) -> dict:
        _, index = key
        study = self.studies[index]
        chosen = self._chosen[study]
        series = np.stack(
            [
                read_array(self.cache_dir, uid)[_resample_positions(n, self.slices_per_series)]
                for uid, n in zip(chosen["SeriesInstanceUID"], chosen["n_kept"], strict=True)
            ]
        )  # (N, K, H, W)
        return {
            "study": study,
            "series_ids": chosen["SeriesInstanceUID"].tolist(),
            "series": series,
            "series_type": chosen["series_type"].to_numpy(np.int64),
            "targets": self.targets[index],
            "weights": self.weights[index],
        }


def collate_studies(items: list[dict]) -> dict:
    """Batch Dataset items, padding the Series axis to the largest N with zeros.

    Returns torch tensors: `series` uint8 `(B, N, K, H, W)`, `series_type` int64 `(B, N)`
    (0 at padding), `series_mask` bool `(B, N)` (True for a real Series), `targets` and
    `weights` float32 `(B, 12)`; and `study`, the list of Study UIDs.
    """
    import torch

    n_max = max(len(item["series_ids"]) for item in items)
    _, k, h, w = items[0]["series"].shape
    series = torch.zeros((len(items), n_max, k, h, w), dtype=torch.uint8)
    series_type = torch.zeros((len(items), n_max), dtype=torch.int64)
    mask = torch.zeros((len(items), n_max), dtype=torch.bool)
    for b, item in enumerate(items):
        n = len(item["series_ids"])
        series[b, :n] = torch.from_numpy(item["series"])
        series_type[b, :n] = torch.from_numpy(item["series_type"])
        mask[b, :n] = True
    return {
        "study": [item["study"] for item in items],
        "series": series,
        "series_type": series_type,
        "series_mask": mask,
        "targets": torch.from_numpy(np.stack([item["targets"] for item in items])),
        "weights": torch.from_numpy(np.stack([item["weights"] for item in items])),
    }


def _ok_series(series_table: pd.DataFrame, cache_index: pd.DataFrame) -> pd.DataFrame:
    ok = cache_index.loc[cache_index["status"] == "ok", ["SeriesInstanceUID", "n_kept"]]
    catalog = series_table.merge(ok, on="SeriesInstanceUID", how="inner")
    catalog["series_type"] = [
        series_type(p, f)
        for p, f in zip(catalog["Anatomical_Plane"], catalog["Fluid_Sensitive"], strict=True)
    ]
    return catalog[["StudyInstanceUID", "SeriesInstanceUID", "series_type", "n_kept"]]


def _choose_series(group: pd.DataFrame, max_series: int) -> pd.DataFrame:
    # Deterministic: by type, longest first (UID breaks ties); over max_series, one per type
    # first, then the longest of the rest.
    ranked = group.sort_values(["series_type", "n_kept", "SeriesInstanceUID"], ascending=[True, False, True])
    if len(ranked) <= max_series:
        return ranked
    first = ranked.drop_duplicates("series_type")
    rest = ranked.drop(first.index).sort_values(["n_kept", "SeriesInstanceUID"], ascending=[False, True])
    return pd.concat([first, rest]).head(max_series)


def _resample_positions(n_slices: int, k: int) -> np.ndarray:
    # K indices spread evenly from the first to the last Slice, rounded half up.
    return np.floor(np.linspace(0, n_slices - 1, k) + 0.5).astype(np.int64)
