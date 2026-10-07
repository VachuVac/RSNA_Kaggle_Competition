"""Shared fixtures. Synthetic inputs only: nothing here touches Raw Data, the Cache or Z:."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import MRImageStorage, generate_uid

from rsna.data.cache import EXCLUDED_COLUMNS, write_array, write_exclusions, write_params
from rsna.data.cache import write_index as write_cache_index
from rsna.data.raw import SLICE_SUFFIX, SPLIT_DIRS, slice_path
from rsna.data.transform import TransformParams
from rsna.preprocess.raw_sample import INDEX_COLUMNS, write_index


def pytest_configure(config: pytest.Config) -> None:
    # CLAUDE.md hard rule 9: with every GPU hidden, a torch backward aborts the interpreter.
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise pytest.UsageError(
            "CUDA_VISIBLE_DEVICES is empty, which aborts torch backward in the Training Container "
            "(CLAUDE.md hard rule 9); unset it or name GPUs, e.g. CUDA_VISIBLE_DEVICES=0"
        )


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
  ram_cache: '/ram-cache'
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
  ram_cache: '{(tmp_path / "ram").as_posix()}'
""",
        encoding="utf8",
    )
    return path


def write_raw_sample(sample: Path, series: dict[tuple[str, str, str], list[int]]) -> Path:
    """Write a Raw Data sample with its index: `{(split, Study, Series): [value per Slice]}`.

    Each Slice is a uniform 6x8 axial Slice of that value, 1 mm apart, with SOPInstanceUID
    `<Series>.<i>`; the index also lists one `reference/` file that is not written.
    """
    rows = []
    for (split, study, uid), values in series.items():
        for i, value in enumerate(values):
            path = slice_path(sample, split, study, uid, f"{uid}.{i}")
            write_dicom(
                path,
                np.full((6, 8), value, dtype=np.uint16),
                pydicom.uid.ExplicitVRLittleEndian,
                SOPInstanceUID=path.stem,
                ImagePositionPatient=[0, 0, float(i)],
                ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
                PixelSpacing=[1.0, 1.0],
                InstanceNumber=i + 1,
            )
            rows.append(
                [path.relative_to(sample).as_posix(), path.stat().st_size, split, study, uid, path.stem, ""]
            )
    rows.append(["reference/MR_small_implicit.dcm", 1, "reference", None, None, None, ""])
    write_index(pd.DataFrame(rows, columns=INDEX_COLUMNS), sample)
    return sample


@pytest.fixture
def make_raw_sample():
    return write_raw_sample


CACHE_VERSION = "s256-mmpad-p005-995"


def write_cache_version(
    cache: Path, arrays: dict[str, np.ndarray] | None = None, commit: str = "abc123"
) -> Path:
    """Write Cache version `CACHE_VERSION` under `cache` and return its directory.

    It holds `arrays` (`{Series: (S, H, W) uint8}`; default: a (2, 4, 4) array of ones as `1.1`
    and a (3, 4, 4) array of zeros as `1.2`) plus one `empty` Series, `1.9`.
    """
    if arrays is None:
        arrays = {"1.1": np.ones((2, 4, 4), np.uint8), "1.2": np.zeros((3, 4, 4), np.uint8)}
    directory = cache / CACHE_VERSION
    write_params(directory, TransformParams(), git_commit=commit)
    rows = [{"SeriesInstanceUID": s, "array": write_array(directory, s, a)} for s, a in arrays.items()]
    rows.append({"SeriesInstanceUID": "1.9", "array": None})
    write_cache_index(directory, pd.DataFrame(rows))
    write_exclusions(directory, pd.DataFrame(columns=list(EXCLUDED_COLUMNS)))
    return directory


@pytest.fixture
def make_cache_version():
    return write_cache_version


def write_run(
    run_dir: Path,
    folds: list[int],
    *,
    slices: int = 4,
    max_series: int = 2,
    cache_version: str = CACHE_VERSION,
    model=None,
    missing_best: tuple[int, ...] = (),
    proxies: dict[str, str] | None = None,
) -> dict:
    """A run directory as `rsna.train.run` leaves it, with the `tiny` encoder; returns its config.

    Units are (fold, seed 0) for `folds`; each has `last.pt` (epoch 3) and `best.pt` (epoch 1,
    fold-validation macro AUC 0.5 + fold / 10) unless its fold is in `missing_best`. `model(cfg,
    fold)` gives a unit's model (default: a freshly built one). `proxies` is the config's
    `predict.proxies`.
    """
    # torch only here: the Prep Env runs tests that import this file and has no torch.
    import torch

    from rsna.models.study_model import build_model
    from rsna.train.config import dump_config, load_base
    from rsna.train.run import BEST_FILE, CHECKPOINT_FILE, unit_dir

    cfg = load_base()
    cfg["folds"], cfg["seeds"] = list(folds), [0]
    cfg["data"] |= {"targets": "tiny", "cache_version": cache_version,
                    "slices_per_series": slices, "max_series": max_series}  # fmt: skip
    cfg["model"] |= {"encoder": "tiny", "pretrained": False, "encoder_chunk": 8, "compile": False,
                     "gru_hidden": 8, "attention_hidden": 4}  # fmt: skip
    cfg["predict"]["proxies"] = proxies
    dump_config(cfg, run_dir)
    for fold in folds:
        state = (model(cfg, fold) if model else build_model(cfg["model"], None)).state_dict()
        directory = unit_dir(run_dir, fold, 0)
        directory.mkdir(parents=True)
        for name, epoch in ((CHECKPOINT_FILE, 3), (BEST_FILE, 1)):
            if name == BEST_FILE and fold in missing_best:
                continue
            checkpoint = {"epoch": epoch, "step_in_epoch": 4, "model_state_dict": state, "cfg": cfg,
                          "cv_auc": 0.5 + fold / 10, "optimizer_state_dict": {"state": {}},
                          "scheduler_state_dict": {}, "history": []}  # fmt: skip
            torch.save(checkpoint, directory / name)
    return cfg


@pytest.fixture
def make_run():
    return write_run
