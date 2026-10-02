"""Slice header inspection: why a Slice's pixel data does not match what its header declares.

Diagnostic for Slices the Preprocessing Pass excluded as `decode_error` (ticket 12 of milestone
4). `inspect_slice` reads one Slice's header and the raw bytes of its PixelData element without
decoding them, and sets the length the header declares (Rows x Columns x Samples x Frames x
BitsAllocated / 8) against the length field of the element and the bytes the file actually holds,
so truncation (the file ends early) and a short element (the element itself says fewer bytes) are
told apart. When BitsAllocated is 16 and the bytes are exactly half the declared length, it adds
both readings of those bytes, 8-bit and 16-bit, so the 8-bit-under-a-16-bit-header hypothesis can
be judged from the text alone. `sibling_sop` picks a Slice of the same Series to compare with,
from the manifest (CLAUDE.md hard rule 2). `scripts/inspect_slices.py` wires it up; it runs in the
Prep Env against `Z:` and in the Training Container against the Raw Data sample. It changes
nothing: the transform and `decode_slice` stay as they are.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom import dcmread
from pydicom.dataelem import DataElement, RawDataElement

from rsna.data.raw import TRANSFER_SYNTAXES

HEADER_KEYWORDS = (
    "Rows",
    "Columns",
    "BitsAllocated",
    "BitsStored",
    "HighBit",
    "PixelRepresentation",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "NumberOfFrames",
    "Manufacturer",
    "ManufacturerModelName",
    "SoftwareVersions",
)
ENCAPSULATED_LENGTH = 0xFFFFFFFF


@dataclass(frozen=True)
class Reading:
    """One interpretation of a Slice's PixelData bytes as an image.

    `dtype` is `uint8` or `uint16` (little endian), `shape` the (rows, columns) the values were
    laid out in, `row_correlation` the Pearson correlation between each image row and the next
    (near 1 for anatomy, near 0 for noise; `nan` for a constant image or a single row).
    """

    dtype: str
    shape: tuple[int, int]
    minimum: int
    maximum: int
    mean: float
    row_correlation: float


@dataclass(frozen=True)
class SliceHeader:
    """What one Slice's header declares and what its file holds.

    `header` maps each of `HEADER_KEYWORDS` to its value as a string, `None` when absent.
    `declared_bytes` is the native pixel data length the header implies (`None` when a factor is
    missing); `element_length` is the PixelData element's own length field (`None` without
    PixelData, `ENCAPSULATED_LENGTH` for compressed data); `value_bytes` the bytes present.
    `odd_byte_max` is the largest odd-indexed byte: for genuine little-endian 16-bit data with
    BitsStored b it is below 2**(b - 8), for 8-bit pixels it spans the image's range.
    `readings` holds the 8-bit and 16-bit readings when BitsAllocated is 16 and the bytes are
    exactly half the declared length, else is empty.
    """

    path: Path
    file_bytes: int
    transfer_syntax: str
    header: dict[str, str | None]
    pixel_vr: str | None
    declared_bytes: int | None
    element_length: int | None
    value_bytes: int | None
    odd_byte_max: int | None
    readings: tuple[Reading, ...]

    @property
    def verdict(self) -> str:
        """One phrase saying how the bytes present compare with the header, e.g. `matches`."""
        actual, field, declared = self.value_bytes, self.element_length, self.declared_bytes
        checks = (
            (field is None, "no PixelData"),
            (field == ENCAPSULATED_LENGTH, "encapsulated (compressed); lengths not comparable"),
            (
                field is not None and (actual or 0) < field,
                "truncated file: fewer bytes than the element's length field",
            ),
            (declared is None, "header incomplete; declared length unknown"),
            (actual == declared, "matches"),
            (
                declared is not None and 2 * (actual or 0) == declared,
                "short element: exactly half the declared length",
            ),
            (declared is not None and (actual or 0) < declared, "short element"),
        )
        return next((phrase for failed, phrase in checks if failed), "long element")

    def to_text(self, label: str) -> str:
        """Plain `key: value` lines, headed by `label`, for pasting into a ticket."""
        syntax = TRANSFER_SYNTAXES.get(self.transfer_syntax, "not one of the four")
        lines = [
            f"== {label}",
            f"path: {self.path.as_posix()}",
            f"file_bytes: {self.file_bytes}",
            f"transfer_syntax: {self.transfer_syntax} ({syntax})",
            *(f"{keyword}: {value}" for keyword, value in self.header.items()),
            f"pixel_data_vr: {self.pixel_vr}",
            f"declared_bytes: {self.declared_bytes}",
            f"element_length: {self.element_length}",
            f"value_bytes: {self.value_bytes}",
            f"odd_byte_max: {self.odd_byte_max}",
            f"verdict: {self.verdict}",
        ]
        for r in self.readings:
            lines.append(
                f"as_{r.dtype}{list(r.shape)}: min {r.minimum} max {r.maximum} mean {r.mean:.1f} "
                f"row_correlation {r.row_correlation:.3f}"
            )
        return "\n".join(lines)


def inspect_slice(path: Path) -> SliceHeader:
    """Read one Slice's header and raw PixelData bytes; never decodes pixels.

    Reads the whole file once. Raises `OSError` for a file that cannot be opened and pydicom's
    errors for one that is not DICOM.
    """
    ds = dcmread(path)
    header = {k: (str(ds[k].value) if k in ds and not ds[k].is_empty else None) for k in HEADER_KEYWORDS}
    element = ds.get_item("PixelData") if "PixelData" in ds else None
    raw = _raw_bytes(element)
    declared = _declared_bytes(header)
    bits_allocated = _int(header["BitsAllocated"])
    readings: tuple[Reading, ...] = ()
    if bits_allocated == 16 and raw is not None and declared is not None and 2 * len(raw) == declared:
        rows, columns = _int(header["Rows"]), _int(header["Columns"])
        readings = (
            _reading(np.frombuffer(raw, "<u1"), (rows, columns)),
            _reading(np.frombuffer(raw[: len(raw) // 2 * 2], "<u2"), (rows // 2, columns)),
        )
    return SliceHeader(
        path=path,
        file_bytes=path.stat().st_size,
        transfer_syntax=str(ds.file_meta.get("TransferSyntaxUID", "")),
        header=header,
        pixel_vr=None if element is None else str(element.VR),
        declared_bytes=declared,
        element_length=None if element is None else _element_length(element),
        value_bytes=None if raw is None else len(raw),
        odd_byte_max=int(np.frombuffer(raw, np.uint8)[1::2].max()) if raw and len(raw) > 1 else None,
        readings=readings,
    )


def sibling_sop(manifest: pd.DataFrame, split: str, study: str, series: str, sop: str) -> str | None:
    """Another Slice of the same Series to compare with: the next SOPInstanceUID, else the previous.

    `manifest` needs the columns `split`, `StudyInstanceUID`, `SeriesInstanceUID`,
    `SOPInstanceUID` (the manifest, or the Raw Data sample's index). The order is the manifest's
    SOPInstanceUID order, not anatomical. Returns `None` when the Series has no other Slice;
    raises `KeyError` when `sop` is not listed in that Series.
    """
    sops = sorted(
        manifest.loc[
            (manifest["split"] == split)
            & (manifest["StudyInstanceUID"] == study)
            & (manifest["SeriesInstanceUID"] == series),
            "SOPInstanceUID",
        ]
    )
    if sop not in sops:
        raise KeyError(f"SOP {sop} is not in the manifest for Series {series} of Study {study} ({split})")
    i = sops.index(sop)
    if i + 1 < len(sops):
        return sops[i + 1]
    return sops[i - 1] if i > 0 else None


def _raw_bytes(element: DataElement | RawDataElement | None) -> bytes | None:
    if element is None:
        return None
    value = element.value
    return bytes(value) if value is not None else b""


def _element_length(element: DataElement | RawDataElement) -> int:
    # A RawDataElement keeps the length field as read; a converted element only has its value.
    return int(element.length) if isinstance(element, RawDataElement) else len(element.value or b"")


def _declared_bytes(header: dict[str, str | None]) -> int | None:
    factors = [_int(header[k]) for k in ("Rows", "Columns", "SamplesPerPixel", "BitsAllocated")]
    if any(f is None for f in factors):
        return None
    rows, columns, samples, bits = factors
    frames = _int(header["NumberOfFrames"]) or 1
    return rows * columns * samples * frames * bits // 8


def _int(value: str | None) -> int | None:
    return None if value is None else int(float(value))


def _reading(values: np.ndarray, shape: tuple[int, int]) -> Reading:
    image = values[: shape[0] * shape[1]].reshape(shape).astype(np.float64)
    return Reading(
        dtype=str(values.dtype.name),
        shape=shape,
        minimum=int(values.min()),
        maximum=int(values.max()),
        mean=float(values.mean()),
        row_correlation=_row_correlation(image),
    )


def _row_correlation(image: np.ndarray) -> float:
    if image.shape[0] < 2:
        return float("nan")
    a, b = image[:-1].ravel(), image[1:].ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
