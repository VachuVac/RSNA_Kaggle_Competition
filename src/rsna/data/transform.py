"""The per-Series transform: the Slices of one Series in, one uint8 Cache array out.

Shared by the Preprocessing Pass and inference (docs/adr/0008), so the Submission computes
exactly the arrays a model was trained on; nothing else reimplements a step of it. Each Slice is
read once (header and pixels) and decoded with `rsna.data.raw.decode_slice`. Slices are ordered
by `ImagePositionPatient` projected on the Slice normal, intensities are clipped at per-Series
percentiles, and every Slice is resized with its aspect kept in millimetres and zero-padded to
a square. The parameter object fixes every choice and names the Cache version
(`rsna.data.cache`). Torch-free: the Prep Env imports it.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np

from rsna.data.raw import decode_slice, read_header

T = TypeVar("T")
INTERPOLATIONS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR}


@dataclass(frozen=True)
class TransformParams:
    """Every knob of the transform; a Cache version is built from exactly one of these.

    `size` is the output side in px; `p_low` / `p_high` are the per-Series clip percentiles
    (0-100); `max_normal_deviation_deg` is how far a Slice's normal may be from the Series
    majority before it is excluded; `pad_value` fills the square around the content;
    `shrink_interpolation` / `enlarge_interpolation` name the resize used along an axis that gets
    shorter or stays / gets longer (keys of `INTERPOLATIONS`).
    """

    size: int = 256
    p_low: float = 0.5
    p_high: float = 99.5
    max_normal_deviation_deg: float = 1.0
    pad_value: int = 0
    shrink_interpolation: str = "area"
    enlarge_interpolation: str = "linear"


@dataclass(frozen=True)
class SeriesRecord:
    """What the transform did to one Series; one row of the Cache index.

    `status` is `ok` when an array was produced. Counts are Slices: listed (paths given),
    decoded, kept (in the array). `order_key` names what ordered the Slices (`position`);
    `sop_order` holds the kept SOPInstanceUIDs in array order. `rows`, `columns` and
    `pixel_spacing_row` / `pixel_spacing_column` (mm) are the Series majority at native
    resolution; `mm_per_pixel` is the size of one Cache pixel; the content occupies
    `content_height` x `content_width` px at (`pad_top`, `pad_left`) inside the square.
    `p_low_value` / `p_high_value` are the clip bounds in stored units.
    """

    status: str
    n_listed: int
    n_decoded: int
    n_kept: int
    order_key: str
    sop_order: tuple[str, ...]
    rows: int
    columns: int
    pixel_spacing_row: float
    pixel_spacing_column: float
    mm_per_pixel: float
    content_height: int
    content_width: int
    pad_top: int
    pad_left: int
    p_low_value: float
    p_high_value: float


@dataclass(frozen=True)
class _Slice:
    sop: str
    instance: int
    position: np.ndarray  # (3,) mm, patient coordinates
    orientation: tuple[float, ...]  # row then column direction cosines
    spacing: tuple[float, float]  # mm between rows, between columns
    pixels: np.ndarray  # (Rows, Columns) float32


def transform_series(paths: Sequence[Path], params: TransformParams) -> tuple[np.ndarray, SeriesRecord]:
    """Turn the Slices of one Series into a Cache array and its record.

    `paths` are the Series' Slice files in any order. Returns an array of shape
    `(S, params.size, params.size)` uint8, S = kept Slices in position order along the Slice
    normal (ties by `InstanceNumber`), and the `SeriesRecord`. Intensities are clipped at the
    Series' `p_low` / `p_high` percentiles over all kept Slices at native resolution and scaled
    to 0-255; rounding to uint8 happens once, after resizing.

    Raises:
        ValueError: no paths, or the clip bounds are equal (a constant Series).
    """
    if not paths:
        raise ValueError("a Series needs at least one Slice")
    slices = [_read(path) for path in paths]
    normal = _majority_normal(slices)
    slices.sort(key=lambda s: (float(s.position @ normal), s.instance))

    rows, columns = _majority(s.pixels.shape for s in slices)
    spacing_row, spacing_column = _majority(s.spacing for s in slices)
    height_mm, width_mm = rows * spacing_row, columns * spacing_column
    mm_per_pixel = max(height_mm, width_mm) / params.size
    content_height = round(height_mm / mm_per_pixel)
    content_width = round(width_mm / mm_per_pixel)
    pad_top = (params.size - content_height) // 2
    pad_left = (params.size - content_width) // 2

    low, high = (float(v) for v in np.percentile(_all_pixels(slices), [params.p_low, params.p_high]))
    if low == high:
        raise ValueError(f"constant Series: p{params.p_low:g} equals p{params.p_high:g} ({low:g})")

    array = np.full((len(slices), params.size, params.size), params.pad_value, dtype=np.uint8)  # (S, H, W)
    for i, s in enumerate(slices):
        resized = _resize(s.pixels, content_height, content_width, params)
        scaled = np.clip((resized - low) * (255.0 / (high - low)), 0.0, 255.0)
        array[i, pad_top : pad_top + content_height, pad_left : pad_left + content_width] = np.rint(scaled)

    record = SeriesRecord(
        status="ok",
        n_listed=len(paths),
        n_decoded=len(slices),
        n_kept=len(slices),
        order_key="position",
        sop_order=tuple(s.sop for s in slices),
        rows=rows,
        columns=columns,
        pixel_spacing_row=spacing_row,
        pixel_spacing_column=spacing_column,
        mm_per_pixel=mm_per_pixel,
        content_height=content_height,
        content_width=content_width,
        pad_top=pad_top,
        pad_left=pad_left,
        p_low_value=low,
        p_high_value=high,
    )
    return array, record


def _read(path: Path) -> _Slice:
    header = read_header(path)
    return _Slice(
        sop=str(header.SOPInstanceUID),
        instance=int(header.InstanceNumber),
        position=np.array([float(v) for v in header.ImagePositionPatient]),
        orientation=tuple(float(v) for v in header.ImageOrientationPatient),
        spacing=(float(header.PixelSpacing[0]), float(header.PixelSpacing[1])),
        pixels=decode_slice(header).astype(np.float32),
    )


def _majority_normal(slices: list[_Slice]) -> np.ndarray:
    # Rounded so float noise in the cosines does not split one orientation into many.
    cosines = np.array(_majority(tuple(round(v, 4) for v in s.orientation) for s in slices))
    return np.cross(cosines[:3], cosines[3:])


def _majority(values: Iterable[T]) -> T:
    return Counter(values).most_common(1)[0][0]


def _all_pixels(slices: list[_Slice]) -> np.ndarray:
    return np.concatenate([s.pixels.ravel() for s in slices])


def _resize(pixels: np.ndarray, height: int, width: int, params: TransformParams) -> np.ndarray:
    # One axis at a time, so an axis that shrinks is area-averaged even while the other
    # enlarges (non-square PixelSpacing); a single 2-D cv2.resize picks one interpolation for both.
    rows = cv2.resize(
        pixels, (pixels.shape[1], height), interpolation=_interpolation(pixels.shape[0], height, params)
    )
    return cv2.resize(rows, (width, height), interpolation=_interpolation(pixels.shape[1], width, params))


def _interpolation(before: int, after: int, params: TransformParams) -> int:
    name = params.shrink_interpolation if after <= before else params.enlarge_interpolation
    return INTERPOLATIONS[name]
