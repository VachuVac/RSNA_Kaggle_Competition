import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydicom.uid import ExplicitVRLittleEndian

from rsna.config import load_paths
from rsna.data import cache
from rsna.data.raw import slice_path
from rsna.data.transform import TransformParams
from rsna.preprocess.manifest import MANIFEST_FILE, build_manifest, write_manifest
from rsna.preprocess.preprocessing_pass import run_pass
from rsna.preprocess.raw_sample import read_index, sample_dir

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preprocess.py"
# (split, Study, Series): Slice count
SERIES = {("train", "1", "1.1"): 3, ("train", "1", "1.2"): 2, ("test", "9", "9.1"): 2}
VALUES = (100, 250, 300)  # stored value of every pixel of the z-th Slice


def write_raw_data(raw, make_dicom):
    for (split, study, series), n in SERIES.items():
        for z in range(n):
            sop = f"{series}.{z}"
            make_dicom(
                slice_path(raw, split, study, series, sop),
                np.full((6, 8), VALUES[z]),
                ExplicitVRLittleEndian,
                SOPInstanceUID=sop,
                ImagePositionPatient=[0, 0, float(n - z)],
                ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
                PixelSpacing=[1.0, 1.0],
                InstanceNumber=z + 1,
            )
    return build_manifest(raw)


def test_pass_writes_one_array_per_series(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run_pass(manifest, tmp_path / "raw", tmp_path / "cache", TransformParams())

    assert sorted(p.name for p in (directory / "series").iterdir()) == ["1.1.npy", "1.2.npy", "9.1.npy"]


def test_pass_index_holds_the_series_records(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run_pass(manifest, tmp_path / "raw", tmp_path / "cache", TransformParams())

    index = cache.read_index(directory).set_index("SeriesInstanceUID")
    assert index.loc["9.1", ["split", "StudyInstanceUID", "status", "n_kept", "array"]].tolist() == [
        "test",
        "9",
        "ok",
        2,
        "series/9.1.npy",
    ]
    # Position along the normal (0, 0, 1) runs opposite to the SOP suffixes.
    assert list(index.loc["1.1", "sop_order"]) == ["1.1.2", "1.1.1", "1.1.0"]
    assert (index.loc["1.1", "content_height"], index.loc["1.1", "pad_top"]) == (192, 32)  # 6 / 8 * 256


def test_pass_arrays_read_back_memory_mapped(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run_pass(manifest, tmp_path / "raw", tmp_path / "cache", TransformParams())

    array = cache.read_array(directory, "1.1")
    assert isinstance(array, np.memmap)
    assert (array.shape, array.dtype) == ((3, 256, 256), np.uint8)
    # Slices 300, 250, 100 in position order; p0.5 = 100, p99.5 = 300; 150 / 200 * 255 = 191.25.
    assert [int(array[i, 128, 128]) for i in range(3)] == [255, 191, 0]


def test_pass_writes_the_version_directory_named_from_the_parameters(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run_pass(manifest, tmp_path / "raw", tmp_path / "cache", TransformParams(), git_commit="abc")

    assert directory == tmp_path / "cache" / "s256-mmpad-p005-995"
    assert cache.read_params(directory)["git_commit"] == "abc"


def test_pass_ignores_manifest_rows_outside_the_raw_data_layout(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    reference = manifest.iloc[:1].assign(split="reference", SeriesInstanceUID="r", relpath="reference/x.dcm")

    directory = run_pass(
        pd.concat([manifest, reference]), tmp_path / "raw", tmp_path / "cache", TransformParams()
    )

    assert sorted(cache.read_index(directory)["SeriesInstanceUID"]) == ["1.1", "1.2", "9.1"]


def test_limit_processes_only_the_first_series(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run_pass(manifest, tmp_path / "raw", tmp_path / "cache", TransformParams(), limit=2)

    assert cache.read_index(directory)["SeriesInstanceUID"].tolist() == ["9.1", "1.1"]


def test_script_runs_the_pass_from_the_profile(tmp_path, make_dicom, synthetic_paths_yaml):
    write_manifest(write_raw_data(tmp_path / "raw", make_dicom), tmp_path / "cache" / MANIFEST_FILE)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--profile", "synthetic", "--paths", str(synthetic_paths_yaml)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert len(cache.read_index(tmp_path / "cache" / "s256-mmpad-p005-995")) == 3


@pytest.mark.slow
def test_pass_over_the_raw_data_sample_keeps_every_series(tmp_path):
    sample = sample_dir(load_paths("container").cache)
    if not sample.is_dir():
        pytest.skip(f"no Raw Data sample at {sample}")

    directory = run_pass(read_index(sample), sample, tmp_path / "cache", TransformParams())

    index = cache.read_index(directory)
    assert len(index) > 0
    assert set(index["status"]) == {"ok"}
    for series, n_kept in zip(index["SeriesInstanceUID"], index["n_kept"], strict=True):
        assert cache.read_array(directory, series).shape == (n_kept, 256, 256)
