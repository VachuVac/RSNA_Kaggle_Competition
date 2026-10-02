"""Raw Data access: Slice paths composed from identifiers, never from the filesystem.

The Raw Data tree on Z: is `<raw>/<split>_series/<Study>/<Series>/<SOP>.dcm`. This module is
the only place that layout is spelled out. Listing a Series' Slices goes through the manifest
(CLAUDE.md hard rule 2: the share is never enumerated); only on a local disk without a manifest
(the Kaggle Runtime's test set, the Raw Data sample) is one Series directory listed.
DICOM decoding lives here too, so the Prep Env, the Training Container and the Submission
notebook decode every Slice the same way.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom import Dataset, dcmread
from pydicom.filereader import read_file_meta_info
from pydicom.pixels import get_decoder, pixel_array

SPLIT_DIRS = {"train": "train_series", "test": "test_series"}
SLICE_SUFFIX = ".dcm"
# The four the competition names (docs/competition/dataset-description.md), UID -> short name.
TRANSFER_SYNTAXES = {
    "1.2.840.10008.1.2.1": "Explicit VR LE",
    "1.2.840.10008.1.2": "Implicit VR LE",
    "1.2.840.10008.1.2.4.70": "JPEG Lossless",
    "1.2.840.10008.1.2.4.90": "JPEG 2000",
}
COMPRESSED = ("1.2.840.10008.1.2.4.70", "1.2.840.10008.1.2.4.90")
DECODING_PLUGIN = "pylibjpeg"


def series_dir(raw: Path | None, split: str, study: str, series: str) -> Path:
    """Directory holding the Slices of one Series.

    Raises ValueError for an unknown split or when `raw` is `None` (a profile without Raw Data,
    e.g. `container`; see docs/adr/0003).
    """
    if raw is None:
        raise ValueError("This paths profile has no Raw Data (raw is None); only windows reaches Z:")
    if split not in SPLIT_DIRS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_DIRS)}")
    return raw / SPLIT_DIRS[split] / study / series


def slice_path(raw: Path | None, split: str, study: str, series: str, sop: str) -> Path:
    """Path of one Slice's `.dcm` file. Raises ValueError for an unknown split."""
    return series_dir(raw, split, study, series) / f"{sop}{SLICE_SUFFIX}"


def slice_paths(raw: Path | None, manifest: pd.DataFrame, split: str, study: str, series: str) -> list[Path]:
    """Paths of every Slice of a Series listed in the manifest.

    `manifest` needs the columns `split`, `StudyInstanceUID`, `SeriesInstanceUID`,
    `SOPInstanceUID`. Paths are composed with `slice_path`, so the layout is spelled out once.
    Order is by SOPInstanceUID for determinism only; it is not anatomical order. Never touches
    the filesystem; a Series absent from the manifest yields an empty list.
    """
    rows = manifest[
        (manifest["split"] == split)
        & (manifest["StudyInstanceUID"] == study)
        & (manifest["SeriesInstanceUID"] == series)
    ].sort_values("SOPInstanceUID")
    return [slice_path(raw, split, study, series, sop) for sop in rows["SOPInstanceUID"]]


def listed_slice_paths(raw: Path | None, split: str, study: str, series: str) -> list[Path]:
    """Paths of the `.dcm` files in one Series directory, sorted by name; reads the directory.

    For a local disk with no manifest (the Kaggle Runtime's test set): one directory listing per
    Series, built from the Series table. Never call it on `Z:`, where listing every Series is the
    enumeration CLAUDE.md hard rule 2 forbids; use `slice_paths` with the manifest there. Order
    is for determinism only, not anatomical order.

    Raises:
        FileNotFoundError: the Series directory does not exist.
        ValueError: as `series_dir`.
    """
    directory = series_dir(raw, split, study, series)
    with os.scandir(directory) as entries:
        names = sorted(e.name for e in entries if e.name.endswith(SLICE_SUFFIX) and e.is_file())
    return [directory / name for name in names]


def read_transfer_syntax(path: Path) -> str:
    """Transfer Syntax UID of one Slice, read from its file meta only (no pixel data)."""
    return str(read_file_meta_info(path).TransferSyntaxUID)


def read_header(path: Path) -> Dataset:
    """Every element of one Slice, file meta in `.file_meta`; pixel data is read but not decoded.

    Raises pydicom's errors for a file that is not DICOM.
    """
    return dcmread(path)


def decode_slice(src: Path | Dataset) -> np.ndarray:
    """Stored pixel values of one single-frame Slice: shape (Rows, Columns), dtype as stored.

    `src` is the Slice's path, or its `read_header` result so a caller that needs the header too
    reads the file once. No rescale, windowing or normalisation. Compressed pixel data is always
    decoded by pylibjpeg (never Pillow or GDCM, even where installed), so every environment
    yields the same array.
    Raises pydicom's errors for an unreadable file, and RuntimeError for a transfer syntax that
    pylibjpeg's installed plugins cannot decode (RLE, for one).
    """
    return pixel_array(src, decoding_plugin=DECODING_PLUGIN)


def missing_decoders() -> list[str]:
    """Short names of the compressed `TRANSFER_SYNTAXES` that `decode_slice` cannot decode here.

    Empty when pylibjpeg and its JPEG Lossless and JPEG 2000 plugins are installed. pydicom looks
    for plugins once, at import, so packages installed after that are not seen.
    """
    return [
        TRANSFER_SYNTAXES[uid]
        for uid in COMPRESSED
        if DECODING_PLUGIN not in get_decoder(uid).available_plugins
    ]
