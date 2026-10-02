"""The per-Series transform: the Slices of one Series in, one uint8 Cache array out.

Shared by the Preprocessing Pass and inference (docs/adr/0008), so the Submission computes
exactly the arrays a model was trained on; nothing else reimplements a step of it. Each Slice is
read once (header and pixels) and decoded with `rsna.data.raw.decode_slice`, put on one scale
(Rescale, `MONOCHROME1` inverted), and excluded when undecodable, off the Series plane or at a
repeated position; excluded Slices are recorded, never replaced by blank ones. Kept Slices are
ordered by `ImagePositionPatient` projected on the Slice normal, intensities are clipped at
per-Series percentiles, and every Slice is resized with its aspect kept in millimetres and
zero-padded to a square. The parameter object fixes every choice and names the Cache version
(`rsna.data.cache`). Torch-free: the Prep Env imports it.
"""

import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np
from pydicom import Dataset
from pydicom.errors import InvalidDicomError

from rsna.data.raw import decode_slice, read_header

T = TypeVar("T")
INTERPOLATIONS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR}
EXCLUSION_REASONS = ("decode_error", "off_plane", "duplicate_position")
# SeriesRecord fields counting kept Slices with odd geometry (story 43).
ODD_GEOMETRY_FIELDS = (
    "kept_other_shape",
    "kept_without_position",
    "kept_without_orientation",
    "kept_without_spacing",
)
# What pydicom and pylibjpeg raise for a file that opens but is not a decodable Slice (not
# DICOM, truncated, missing or malformed pixel tags, unsupported syntax). OSError is absent on
# purpose: an unreachable file (dropped share) fails the Series instead of shortening it.
DECODE_ERRORS = (
    InvalidDicomError,
    EOFError,
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    NotImplementedError,
    RuntimeError,
)
# Positions along the normal closer than this are one position (float noise in the tags).
DUPLICATE_POSITION_MM = 1e-3
log = logging.getLogger(__name__)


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
class Exclusion:
    """One Slice listed for a Series but not in its array; one row of the Cache exclusions table.

    `sop` is its SOPInstanceUID (the file name when the file cannot be read), `reason` one of
    `EXCLUSION_REASONS`, `message` what was found, for a human.
    """

    sop: str
    reason: str
    message: str


@dataclass(frozen=True)
class SeriesRecord:
    """What the transform did to one Series; one row of the Cache index plus its exclusions.

    `status` is `ok` when an array was produced, `empty` when no Slice was kept, `constant` when
    the clip bounds are equal. Counts are Slices: listed (paths given), decoded, kept (in the
    array), excluded per reason, and kept Slices with odd geometry: of another Rows/Columns
    than the majority (resized like the others), without `ImagePositionPatient`, without
    `ImageOrientationPatient`, without `PixelSpacing` (the majority spacing stands in).
    `order_key` names what ordered the kept Slices (`position`,
    `instance_number`, `sop`; `none` for an empty Series); `sop_order` holds the kept
    SOPInstanceUIDs in array order. `rows`, `columns` and `pixel_spacing_row` /
    `pixel_spacing_column` (mm) are the majority of the kept Slices at native resolution;
    `mm_per_pixel` is the size of one Cache pixel; the content occupies `content_height` x
    `content_width` px at (`pad_top`, `pad_left`) inside the square. `p_low_value` /
    `p_high_value` are the clip bounds in rescaled units. Geometry and bounds are 0 or NaN for
    an empty Series. `exclusions` has one entry per excluded Slice.
    """

    status: str
    n_listed: int
    n_decoded: int
    n_kept: int
    excluded_decode_error: int
    excluded_off_plane: int
    excluded_duplicate_position: int
    kept_other_shape: int
    kept_without_position: int
    kept_without_orientation: int
    kept_without_spacing: int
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
    exclusions: tuple[Exclusion, ...]


@dataclass(frozen=True)
class _Slice:
    sop: str
    instance: int | None
    position: np.ndarray | None  # (3,) mm, patient coordinates
    normal: np.ndarray | None  # (3,) unit, from the row and column direction cosines
    orientation: tuple[float, ...] | None  # row then column direction cosines
    spacing: tuple[float, float] | None  # mm between rows, between columns
    pixels: np.ndarray  # (Rows, Columns) float32, rescaled, MONOCHROME2


@dataclass(frozen=True)
class DecodedSeries:
    """The Slices of one Series read and decoded, before any other exclusion or ordering.

    `n_listed` is the number of paths given; `exclusions` holds the `decode_error` Slices. Opaque
    otherwise: pass it to `transform_decoded`.
    """

    n_listed: int
    slices: tuple[_Slice, ...]
    exclusions: tuple[Exclusion, ...]


def transform_series(
    paths: Sequence[Path], params: TransformParams, *, threads: int = 1
) -> tuple[np.ndarray | None, SeriesRecord]:
    """Turn the Slices of one Series into a Cache array and its record.

    `paths` are the Series' Slice files in any order. Each Slice is decoded, rescaled
    (`RescaleSlope` / `RescaleIntercept`, when present) and inverted if `MONOCHROME1`. Slices
    are excluded, in this order, when they cannot be read or decoded (`decode_error`), when
    their normal is more than `params.max_normal_deviation_deg` from the Series majority
    (`off_plane`), or when they repeat an earlier position along the normal
    (`duplicate_position`, the first in order is kept). Kept Slices are ordered by position
    along the normal, ties by `InstanceNumber`; if any lacks position or orientation, by
    `InstanceNumber`; if any lacks that too, by SOPInstanceUID. A Slice of another shape is
    resized like the others.

    Returns an array of shape `(S, params.size, params.size)` uint8, S = kept Slices in order,
    and the `SeriesRecord`. Intensities are clipped at the Series' `p_low` / `p_high`
    percentiles over all kept Slices at native resolution and scaled to 0-255; rounding to uint8
    happens once, after resizing. The array is `None` when no Slice is kept (status `empty`) or
    the bounds are equal (status `constant`). `threads` > 1 reads the Slices concurrently; the
    result does not depend on it. Equal to `transform_decoded(decode_series(paths), params)`,
    for a caller that times the two halves apart.

    Raises:
        ValueError: no paths, or no kept Slice has `PixelSpacing`.
        OSError: a Slice file cannot be opened (missing, share dropped); unlike a file that
            opens but does not decode, that is not the Slice's fault, so the Series fails.
    """
    return transform_decoded(decode_series(paths, threads=threads), params)


def decode_series(paths: Sequence[Path], *, threads: int = 1) -> DecodedSeries:
    """Read and decode every Slice of one Series: the first half of `transform_series`.

    A Slice that cannot be read or decoded becomes a `decode_error` exclusion. `threads` > 1
    reads the Slices concurrently; the result does not depend on it.

    Raises:
        ValueError: no paths.
        OSError: a Slice file cannot be opened.
    """
    if not paths:
        raise ValueError("a Series needs at least one Slice")
    if threads > 1:
        # The share is latency-bound; concurrent reads keep it busy. map keeps the paths' order.
        with ThreadPoolExecutor(threads) as pool:
            read = list(pool.map(_read, paths))
    else:
        read = [_read(path) for path in paths]
    return DecodedSeries(
        n_listed=len(paths),
        slices=tuple(r for r in read if isinstance(r, _Slice)),
        exclusions=tuple(r for r in read if isinstance(r, Exclusion)),
    )


def transform_decoded(
    decoded: DecodedSeries, params: TransformParams
) -> tuple[np.ndarray | None, SeriesRecord]:
    """The second half of `transform_series`: exclusions, order, intensity, resize and pad.

    Returns and raises as `transform_series` does (`ValueError` when no kept Slice has
    `PixelSpacing`). `decoded` is not modified.
    """
    exclusions = list(decoded.exclusions)
    decoded_slices = list(decoded.slices)

    normal = _majority_normal(decoded_slices)
    kept = _drop_off_plane(decoded_slices, normal, params, exclusions)
    order_key = _order_key(kept, normal)
    kept.sort(key=lambda s: _sort_key(s, order_key, normal))
    if order_key == "position":
        kept = _drop_duplicate_positions(kept, normal, exclusions)

    shape = _majority(s.pixels.shape for s in kept) if kept else None
    counts = {
        "n_listed": decoded.n_listed,
        "n_decoded": len(decoded_slices),
        "n_kept": len(kept),
        **{f"excluded_{reason}": sum(e.reason == reason for e in exclusions) for reason in EXCLUSION_REASONS},
        "kept_other_shape": sum(s.pixels.shape != shape for s in kept),
        "kept_without_position": sum(s.position is None for s in kept),
        "kept_without_orientation": sum(s.orientation is None for s in kept),
        "kept_without_spacing": sum(s.spacing is None for s in kept),
        "sop_order": tuple(s.sop for s in kept),
        "exclusions": tuple(exclusions),
    }
    if not kept:
        return None, SeriesRecord(
            status="empty",
            order_key="none",
            rows=0,
            columns=0,
            pixel_spacing_row=float("nan"),
            pixel_spacing_column=float("nan"),
            mm_per_pixel=float("nan"),
            content_height=0,
            content_width=0,
            pad_top=0,
            pad_left=0,
            p_low_value=float("nan"),
            p_high_value=float("nan"),
            **counts,
        )

    rows, columns = shape
    spacings = [s.spacing for s in kept if s.spacing is not None]
    if not spacings:
        raise ValueError("no kept Slice has PixelSpacing")
    spacing_row, spacing_column = _majority(spacings)
    height_mm, width_mm = rows * spacing_row, columns * spacing_column
    mm_per_pixel = max(height_mm, width_mm) / params.size
    content_height = round(height_mm / mm_per_pixel)
    content_width = round(width_mm / mm_per_pixel)
    pad_top = (params.size - content_height) // 2
    pad_left = (params.size - content_width) // 2
    low, high = (float(v) for v in np.percentile(_all_pixels(kept), [params.p_low, params.p_high]))

    record = SeriesRecord(
        status="constant" if low == high else "ok",
        order_key=order_key,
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
        **counts,
    )
    if low == high:
        return None, record

    array = np.full((len(kept), params.size, params.size), params.pad_value, dtype=np.uint8)  # (S, H, W)
    for i, s in enumerate(kept):
        resized = _resize(s.pixels, content_height, content_width, params)
        scaled = np.clip((resized - low) * (255.0 / (high - low)), 0.0, 255.0)
        array[i, pad_top : pad_top + content_height, pad_left : pad_left + content_width] = np.rint(scaled)
    return array, record


def _read(path: Path) -> _Slice | Exclusion:
    # Only the read and decode are guarded: a failure after them is a bug, and must fail the
    # Series rather than hide as `decode_error` (docs/adr/0008).
    try:
        header = read_header(path)
        stored = decode_slice(header)
    except DECODE_ERRORS as error:
        message = f"{type(error).__name__}: {error}"
        log.warning("decode_error %s: %s", path, message)
        return Exclusion(path.stem, "decode_error", message)
    return _slice(path, header, stored)


def _slice(path: Path, header: Dataset, stored: np.ndarray) -> _Slice:
    orientation = _floats(header, "ImageOrientationPatient", 6)
    normal = None
    if orientation is not None:
        cross = np.cross(orientation[:3], orientation[3:])
        if np.linalg.norm(cross) > 0:
            normal = cross / np.linalg.norm(cross)
    position = _floats(header, "ImagePositionPatient", 3)
    spacing = _floats(header, "PixelSpacing", 2)
    instance = header.get("InstanceNumber")
    return _Slice(
        sop=str(header.get("SOPInstanceUID") or path.stem),
        instance=None if instance in (None, "") else int(instance),
        position=None if position is None else np.array(position),
        normal=normal,
        orientation=orientation if normal is not None else None,
        spacing=None if spacing is None else (spacing[0], spacing[1]),
        pixels=_to_monochrome2(header, stored),
    )


def _floats(header: Dataset, keyword: str, n: int) -> tuple[float, ...] | None:
    value = header.get(keyword)
    if value is None or value == "":
        return None
    values = tuple(float(v) for v in value)
    return values if len(values) == n else None


def _to_monochrome2(header: Dataset, stored: np.ndarray) -> np.ndarray:
    # Absent Rescale means slope 1, intercept 0 (docs/adr/0008).
    slope = float(header.get("RescaleSlope") or 1.0)
    intercept = float(header.get("RescaleIntercept") or 0.0)
    pixels = stored.astype(np.float32) * np.float32(slope) + np.float32(intercept)
    if header.get("PhotometricInterpretation") != "MONOCHROME1":
        return pixels
    # Mirror inside the stored range, so an inverted Slice lands where a MONOCHROME2 Slice of
    # the same Series would, not merely with its contrast flipped.
    bits = int(header.BitsStored)
    lowest, highest = (
        (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if header.PixelRepresentation else (0, 2**bits - 1)
    )
    return np.float32((lowest + highest) * slope + 2 * intercept) - pixels


def _majority_normal(slices: list[_Slice]) -> np.ndarray | None:
    oriented = [s for s in slices if s.orientation is not None]
    if not oriented:
        return None
    # Rounded so float noise in the cosines does not split one orientation into many.
    cosines = np.array(_majority(tuple(round(v, 4) for v in s.orientation) for s in oriented))
    normal = np.cross(cosines[:3], cosines[3:])
    return normal / np.linalg.norm(normal)


def _drop_off_plane(
    slices: list[_Slice], normal: np.ndarray | None, params: TransformParams, exclusions: list[Exclusion]
) -> list[_Slice]:
    # A Slice without orientation cannot be judged; it stays and forces the fallback order.
    kept = []
    for s in slices:
        if normal is not None and s.normal is not None:
            # Signed on purpose: a reversed normal (180 deg) is a mirrored image, not the same view.
            degrees = float(np.degrees(np.arccos(np.clip(s.normal @ normal, -1.0, 1.0))))
            if degrees > params.max_normal_deviation_deg:
                message = f"normal {degrees:.1f} deg from the Series majority"
                exclusions.append(Exclusion(s.sop, "off_plane", message))
                continue
        kept.append(s)
    return kept


def _order_key(slices: list[_Slice], normal: np.ndarray | None) -> str:
    if normal is not None and all(s.position is not None and s.normal is not None for s in slices):
        return "position"
    if all(s.instance is not None for s in slices):
        return "instance_number"
    return "sop"


def _sort_key(s: _Slice, order_key: str, normal: np.ndarray | None) -> tuple:
    if order_key == "position":
        return (_along(s, normal), s.instance is None, s.instance or 0, s.sop)
    if order_key == "instance_number":
        return (s.instance, s.sop)
    return (s.sop,)


def _drop_duplicate_positions(
    slices: list[_Slice], normal: np.ndarray, exclusions: list[Exclusion]
) -> list[_Slice]:
    kept = [slices[0]]
    for s in slices[1:]:
        if _along(s, normal) == _along(kept[-1], normal):
            message = (
                f"same position as {kept[-1].sop} ({float(s.position @ normal):.3f} mm along the normal)"
            )
            exclusions.append(Exclusion(s.sop, "duplicate_position", message))
            continue
        kept.append(s)
    return kept


def _along(s: _Slice, normal: np.ndarray) -> int:
    # Position along the normal in steps of DUPLICATE_POSITION_MM, so the sort (ties by
    # InstanceNumber) and the duplicate check agree on what one position is.
    return round(float(s.position @ normal) / DUPLICATE_POSITION_MM)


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
