"""Study-level training data: which Series and Slices of a Study a model sees, as uint8.

Owns the Study Dataset, its collate function and the determinism contract of training: the
epoch order comes from (seed, epoch) (`epoch_order`, cut into global batches and shared out over
DDP ranks by `epoch_batches` and `rank_shard`) and every random draw for a Study from a
generator seeded by (seed, epoch, Study) (`study_generator`), so the number of GPUs, the
micro-batch size and the DataLoader workers never change what a Study looks like. A Study
contributes at most `max_series` of its Series whose Cache status is `ok`, chosen one per
Series Descriptor type first (`series_type`), each resampled uniformly to K Slices and returned
memory-mapped from the Cache version as uint8 `(N, K, H, W)` (docs/adr/0009). Conversion to
float happens on the GPU in `rsna.train.inputs`. Torch-free at module level (CLAUDE.md, Prep Env).

In training (an `Augmentation` given) a Study also draws: a random Series per type and random
fillers when it has more than `max_series`, a jitter of each resampled Slice position, the
Study-level mirror and per-Series shift-scale-rotate, brightness/contrast and coarse dropout
parameters. Only the parameters are drawn here, on the CPU; `rsna.train.augment` applies them on
the GPU. The mirror flips every chosen Series of the Study together, each along its array axis
closest to patient left-right (`mirror_axes`, from the Series header table), and is never drawn
for a Study with a Series lacking a header. Evaluation (no `Augmentation`) draws nothing.
"""

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.cache import read_array
from rsna.data.tables import FINDINGS, PLANES
from rsna.data.targets import WEIGHT_COLUMNS
from rsna.preprocess.series_headers import IOP_COLUMNS, alignment_with_patient_x

SERIES_TYPES = len(PLANES) * 2  # Anatomical_Plane x Fluid_Sensitive
# The axis of a Series array (K, H, W) a mirror flips: Slice order, rows (H), columns (W); or none.
MIRROR_NONE, MIRROR_SLICES, MIRROR_H, MIRROR_W = -1, 0, 1, 2
AUGMENTATION_KEYS = ("mirror_axis", "affine", "intensity", "dropout")
IDENTITY_AFFINE = (0.0, 1.0, 0.0, 0.0)  # degrees, scale, shift x, shift y
IDENTITY_INTENSITY = (0.0, 1.0)  # brightness, contrast
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Augmentation:
    """Training-time draws of a Study; the `augment` section of the experiment config.

    Each `*_p` is the probability that a Series (the mirror: a Study) gets that transform; a
    Series without it gets identity parameters. `slice_jitter`: the most Slices a resampled
    position moves. Affine: rotation uniform in +-`rotate_deg`, scale 1 +- `scale`, shift +-`shift`
    of the side on each axis. Intensity: `x * contrast + brightness` with brightness +-`brightness`
    and contrast 1 +- `contrast` (x in [0, 1]). Coarse dropout: 1 to `dropout_holes` boxes whose
    sides are uniform in `dropout_size` (fractions of the side), zeroed on every Slice.
    """

    mirror_p: float
    slice_jitter: int
    affine_p: float
    rotate_deg: float
    scale: float
    shift: float
    intensity_p: float
    brightness: float
    contrast: float
    dropout_p: float
    dropout_holes: int
    dropout_size: tuple[float, float]

    @classmethod
    def from_config(cls, section: dict) -> "Augmentation":
        """From the merged config's `augment` section (YAML lists become tuples)."""
        return cls(**section | {"dropout_size": tuple(section["dropout_size"])})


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


def epoch_batches(
    n_studies: int, seed: int, epoch: int, global_batch: int, *, start_step: int = 0
) -> list[list[int]]:
    """The global batches of epoch `epoch` from optimizer step `start_step` (0-based) on.

    `epoch_order` cut into consecutive runs of `global_batch` Study indices; the last may be
    shorter. Starting at a step skips the batches a stopped unit already trained on.
    """
    order = epoch_order(n_studies, seed, epoch)
    return [order[i : i + global_batch] for i in range(start_step * global_batch, n_studies, global_batch)]


def rank_shard(batch: list[int], rank: int, world: int, global_batch: int) -> list[int]:
    """The Studies of global batch `batch` that DDP rank `rank` of `world` trains on.

    Rank r takes positions [r * global_batch / world, (r + 1) * global_batch / world), so a short
    last batch leaves the trailing ranks fewer Studies or none. `world` divides `global_batch`.
    """
    share = global_batch // world
    return batch[rank * share : (rank + 1) * share]


def mirror_axes(headers: pd.DataFrame) -> dict[str, int]:
    """Per Series of the header table, the array axis a mirror flips (`MIRROR_*`).

    That is the axis whose patient direction is closest to patient x (left-right): the row
    direction runs along W, the column direction along H, their cross product (the normal) along
    the Slices. Series whose orientation is missing are left out.
    """
    oriented = headers.dropna(subset=IOP_COLUMNS)
    axes = np.array([MIRROR_W, MIRROR_H, MIRROR_SLICES])[alignment_with_patient_x(oriented).argmax(axis=1)]
    return dict(zip(oriented["SeriesInstanceUID"], axes.tolist(), strict=True))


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
    `targets` a Training Target version (`rsna.data.targets`) holding every Study. Studies without
    an `ok` Series are dropped with a warning; `studies` holds the rest, in the given order, and
    `targets` and `weights` their Training Targets, float32 `(len(studies), 12)`.

    An item is a dict: `study` (UID), `series_ids` (chosen Series, in order), `series` uint8
    `(N, K, H, W)` with N <= `max_series` and K = `slices_per_series`, `series_type` int64
    `(N,)`, `targets` and `weights` float32 `(12,)` in `FINDINGS` order. With `augment` (training)
    it also holds the drawn parameters per Series: `mirror_axis` int64 `(N,)` (`MIRROR_*`),
    `affine` float32 `(N, 4)` (degrees, scale, shift x, shift y as fractions of the side),
    `intensity` float32 `(N, 2)` (brightness, contrast) and `dropout` float32
    `(N, dropout_holes, 4)` (y0, x0, height, width as fractions; unused boxes are 0). Every draw
    comes from `study_generator(seed, epoch, Study)` with the epoch of the key. `headers` is the
    Series header table (`SeriesInstanceUID` and its `IOP_COLUMNS`) the mirror axes come from.
    """

    def __init__(
        self,
        studies: Sequence[str],
        series_table: pd.DataFrame,
        cache_index: pd.DataFrame,
        cache_dir: Path,
        targets: pd.DataFrame,
        *,
        slices_per_series: int,
        max_series: int,
        seed: int = 0,
        augment: Augmentation | None = None,
        headers: pd.DataFrame | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.slices_per_series = slices_per_series
        self.max_series = max_series
        self.seed = seed
        self.augment = augment
        catalog = _ok_series(series_table, cache_index)
        self._groups = dict(
            tuple(catalog[catalog["StudyInstanceUID"].isin(set(studies))].groupby("StudyInstanceUID"))
        )
        dropped = [s for s in studies if s not in self._groups]
        if dropped:
            log.warning("%d Studies have no ok Series and are left out, e.g. %s", len(dropped), dropped[:3])
        self.studies = [s for s in studies if s in self._groups]
        self._chosen = {study: _choose_series(group, max_series) for study, group in self._groups.items()}
        self._mirror_axes = {} if headers is None else mirror_axes(headers)
        rows = targets.set_index("StudyInstanceUID").loc[self.studies]
        self.targets = rows[list(FINDINGS)].to_numpy(np.float32)
        self.weights = rows[list(WEIGHT_COLUMNS)].to_numpy(np.float32)

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, key: tuple[int, int]) -> dict:
        epoch, index = key
        study = self.studies[index]
        rng = None if self.augment is None else study_generator(self.seed, epoch, study)
        chosen = self._chosen[study]
        if rng is not None and len(self._groups[study]) > self.max_series:
            chosen = _draw_series(self._groups[study], self.max_series, rng)
        k = self.slices_per_series
        series = []
        for uid, n in zip(chosen["SeriesInstanceUID"], chosen["n_kept"], strict=True):
            positions = _resample_positions(n, k)
            if rng is not None:
                jitter = self.augment.slice_jitter
                positions = np.sort(np.clip(positions + rng.integers(-jitter, jitter + 1, k), 0, n - 1))
            series.append(read_array(self.cache_dir, uid)[positions])
        item = {
            "study": study,
            "series_ids": chosen["SeriesInstanceUID"].tolist(),
            "series": np.stack(series),  # (N, K, H, W)
            "series_type": chosen["series_type"].to_numpy(np.int64),
            "targets": self.targets[index],
            "weights": self.weights[index],
        }
        if rng is not None:
            item |= _draw_augmentation(item["series_ids"], self._mirror_axes, self.augment, rng)
        return item


def evaluation_item(
    descriptors: Sequence[Mapping[str, object]],
    arrays: Mapping[str, np.ndarray],
    *,
    slices_per_series: int,
    max_series: int,
) -> dict:
    """One Study as `StudyDataset` evaluates it, from Series arrays held in memory (inference).

    `descriptors` are the Study's usable Series as rows of the Series table
    (`SeriesInstanceUID`, `Anatomical_Plane`, `Fluid_Sensitive`), `arrays` their `(S, H, W)`
    uint8 transform outputs by `SeriesInstanceUID`. The same Series choice and K positions as an
    evaluation item; returns `series_ids`, `series` uint8 `(N, K, H, W)` and `series_type`
    int64 `(N,)`.

    Raises:
        ValueError: `descriptors` is empty, or a Series Descriptor has an unknown plane.
    """
    if not descriptors:
        raise ValueError("a Study needs at least one usable Series")
    catalog = pd.DataFrame(
        {
            "SeriesInstanceUID": [d["SeriesInstanceUID"] for d in descriptors],
            "series_type": [series_type(d["Anatomical_Plane"], d["Fluid_Sensitive"]) for d in descriptors],
            "n_kept": [arrays[d["SeriesInstanceUID"]].shape[0] for d in descriptors],
        }
    )
    chosen = _choose_series(catalog, max_series)
    series = [
        arrays[uid][_resample_positions(n, slices_per_series)]
        for uid, n in zip(chosen["SeriesInstanceUID"], chosen["n_kept"], strict=True)
    ]
    return {
        "series_ids": chosen["SeriesInstanceUID"].tolist(),
        "series": np.stack(series),  # (N, K, H, W)
        "series_type": chosen["series_type"].to_numpy(np.int64),
    }


def collate_studies(items: list[dict]) -> dict:
    """Batch Dataset items, padding the Series axis to the largest N with zeros.

    Returns torch tensors: `series` uint8 `(B, N, K, H, W)`, `series_type` int64 `(B, N)`
    (0 at padding), `series_mask` bool `(B, N)` (True for a real Series), `targets` and
    `weights` float32 `(B, 12)`; and `study`, the list of Study UIDs. Training items' augmentation
    parameters (`AUGMENTATION_KEYS`) become `(B, N, ...)` tensors with identity parameters at
    padding.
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
    batch = {
        "study": [item["study"] for item in items],
        "series": series,
        "series_type": series_type,
        "series_mask": mask,
        "targets": torch.from_numpy(np.stack([item["targets"] for item in items])),
        "weights": torch.from_numpy(np.stack([item["weights"] for item in items])),
    }
    if "mirror_axis" in items[0]:  # a training item
        for key, padding in _identity(items[0]).items():
            padded = np.broadcast_to(padding, (len(items), n_max, *padding.shape)).copy()
            for b, item in enumerate(items):
                padded[b, : len(item[key])] = item[key]
            batch[key] = torch.from_numpy(padded)
    return batch


def _identity(item: dict) -> dict[str, np.ndarray]:
    # The parameters of one Series that change nothing, per augmentation key of `item`.
    return {
        "mirror_axis": np.array(MIRROR_NONE, np.int64),
        "affine": np.array(IDENTITY_AFFINE, np.float32),
        "intensity": np.array(IDENTITY_INTENSITY, np.float32),
        "dropout": np.zeros(item["dropout"].shape[1:], np.float32),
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


def _draw_series(group: pd.DataFrame, max_series: int, rng: np.random.Generator) -> pd.DataFrame:
    # Training: a random Series of each type, then random fillers, up to max_series; in type order.
    shuffled = group.iloc[rng.permutation(len(group))]
    first = shuffled.drop_duplicates("series_type")
    fillers = shuffled.drop(first.index).head(max_series - len(first))
    return pd.concat([first, fillers]).sort_values("series_type", kind="stable")


def _draw_augmentation(
    series_ids: list[str], axes: dict[str, int], aug: Augmentation, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    # Draws in a fixed order and count whatever is applied, so every draw is stable per Study.
    n = len(series_ids)
    mirror = rng.random() < aug.mirror_p and all(uid in axes for uid in series_ids)
    mirror_axis = np.array([axes[uid] if mirror else MIRROR_NONE for uid in series_ids], np.int64)
    affine = np.column_stack(
        [
            rng.uniform(-aug.rotate_deg, aug.rotate_deg, n),
            1 + rng.uniform(-aug.scale, aug.scale, n),
            rng.uniform(-aug.shift, aug.shift, (n, 2)),
        ]
    )
    affine[rng.random(n) >= aug.affine_p] = IDENTITY_AFFINE
    intensity = np.column_stack(
        [rng.uniform(-aug.brightness, aug.brightness, n), 1 + rng.uniform(-aug.contrast, aug.contrast, n)]
    )
    intensity[rng.random(n) >= aug.intensity_p] = IDENTITY_INTENSITY
    holes = np.where(rng.random(n) < aug.dropout_p, rng.integers(1, aug.dropout_holes + 1, n), 0)
    size = rng.uniform(*aug.dropout_size, (n, aug.dropout_holes, 2))  # (height, width)
    corner = rng.random((n, aug.dropout_holes, 2)) * (1 - size)  # (y0, x0), box inside the image
    dropout = np.concatenate([corner, size], axis=2)
    dropout[np.arange(aug.dropout_holes)[None, :] >= holes[:, None]] = 0
    return {
        "mirror_axis": mirror_axis,
        "affine": affine.astype(np.float32),
        "intensity": intensity.astype(np.float32),
        "dropout": dropout.astype(np.float32),
    }


def _resample_positions(n_slices: int, k: int) -> np.ndarray:
    # K indices spread evenly from the first to the last Slice, rounded half up.
    return np.floor(np.linspace(0, n_slices - 1, k) + 0.5).astype(np.int64)
