"""Shared fixtures. Synthetic inputs only: nothing here touches Raw Data, the Cache or Z:."""

from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import MRImageStorage, generate_uid

from rsna.data.raw import SLICE_SUFFIX, SPLIT_DIRS

PATHS_YAML = """
windows:
  raw: 'Z:/share/raw'
  kagglehub_cache: 'Z:/share/.kagglehub'
  repo: 'D:/repo'
  cache: 'D:/repo/cache'
  tables: 'D:/repo/cache/tables'
  checkpoints: 'D:/repo/checkpoints'
  submissions: 'D:/repo/submissions'

container:
  raw: null
  repo: '/workspace'
  cache: '/workspace/cache'
  tables: '/workspace/cache/tables'
  checkpoints: '/workspace/checkpoints'
  submissions: '/workspace/submissions'
"""


@pytest.fixture
def paths_yaml(tmp_path: Path) -> Path:
    path = tmp_path / "paths.yaml"
    path.write_text(PATHS_YAML, encoding="utf8")
    return path


def write_raw_tree(raw: Path, layout: dict[str, dict[str, dict[str, dict[str, int]]]]) -> Path:
    """Write a synthetic Raw Data tree: `{split: {Study: {Series: {SOP: size_bytes}}}}`."""
    for split, studies in layout.items():
        for study, series_map in studies.items():
            for series, slices in series_map.items():
                directory = raw / SPLIT_DIRS[split] / study / series
                directory.mkdir(parents=True, exist_ok=True)
                for sop, size in slices.items():
                    (directory / f"{sop}{SLICE_SUFFIX}").write_bytes(b"\0" * size)
    return raw


@pytest.fixture
def make_raw_tree():
    return write_raw_tree


def write_dicom(path: Path, pixels: np.ndarray, transfer_syntax: str, **tags: object) -> Path:
    """Write a one-frame MONOCHROME2 MR Slice with `pixels` (uint16, 12 bits stored).

    Compressed syntaxes are encoded by pydicom, so only those it can encode (JPEG 2000 via
    pylibjpeg-openjpeg; not JPEG Lossless) are possible here. `tags` sets further elements by
    keyword (e.g. `ImagePositionPatient=[0, 0, 1]`), overriding the defaults.
    """
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds.SOPClassUID = MRImageStorage
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    for keyword, value in tags.items():
        setattr(ds, keyword, value)
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    if transfer_syntax == pydicom.uid.ImplicitVRLittleEndian:
        ds.file_meta.TransferSyntaxUID = transfer_syntax
    elif transfer_syntax != pydicom.uid.ExplicitVRLittleEndian:
        ds.compress(transfer_syntax, pixels.astype(np.uint16))
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)
    return path


@pytest.fixture
def make_dicom():
    return write_dicom


@pytest.fixture
def synthetic_paths_yaml(tmp_path: Path) -> Path:
    """A one-profile paths YAML (`synthetic`) whose every location is under `tmp_path`."""
    path = tmp_path / "paths.yaml"
    path.write_text(
        f"""
synthetic:
  raw: '{(tmp_path / "raw").as_posix()}'
  repo: '{tmp_path.as_posix()}'
  cache: '{(tmp_path / "cache").as_posix()}'
  tables: '{(tmp_path / "cache" / "tables").as_posix()}'
  checkpoints: '{(tmp_path / "checkpoints").as_posix()}'
  submissions: '{(tmp_path / "submissions").as_posix()}'
""",
        encoding="utf8",
    )
    return path
