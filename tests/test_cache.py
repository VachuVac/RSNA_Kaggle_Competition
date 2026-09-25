import json

import numpy as np
import pandas as pd
import pytest

from rsna.data.cache import (
    read_array,
    read_index,
    read_params,
    version_dir,
    version_name,
    write_array,
    write_index,
    write_params,
)
from rsna.data.transform import TransformParams


def test_version_name_derives_from_the_parameters():
    assert version_name(TransformParams()) == "s256-mmpad-p005-995"
    assert version_name(TransformParams(size=384, p_low=1.0, p_high=99.0)) == "s384-mmpad-p010-990"


def test_version_directory_sits_in_the_cache_root(tmp_path):
    assert version_dir(tmp_path, TransformParams()) == tmp_path / "s256-mmpad-p005-995"


def test_params_json_holds_parameters_commit_and_library_versions(tmp_path):
    write_params(tmp_path, TransformParams(), git_commit="abc123")

    record = read_params(tmp_path)
    assert record["params"] == {
        "size": 256,
        "p_low": 0.5,
        "p_high": 99.5,
        "max_normal_deviation_deg": 1.0,
        "pad_value": 0,
        "shrink_interpolation": "area",
        "enlarge_interpolation": "linear",
    }
    assert record["git_commit"] == "abc123"
    assert {"numpy", "opencv", "pydicom", "pylibjpeg"} <= set(record["libraries"])


def test_params_json_is_plain_json(tmp_path):
    write_params(tmp_path, TransformParams(), git_commit=None)

    assert json.loads((tmp_path / "params.json").read_text(encoding="utf8"))["git_commit"] is None


def test_a_version_directory_refuses_other_parameters(tmp_path):
    write_params(tmp_path, TransformParams(), git_commit="abc123")

    with pytest.raises(ValueError, match="max_normal_deviation_deg"):
        write_params(tmp_path, TransformParams(max_normal_deviation_deg=2.0), git_commit="abc123")


def test_a_version_directory_refuses_another_commit(tmp_path):
    write_params(tmp_path, TransformParams(), git_commit="first")

    with pytest.raises(ValueError, match="first"):
        write_params(tmp_path, TransformParams(), git_commit="second")


def test_same_parameters_and_commit_reuse_the_version_directory(tmp_path):
    write_params(tmp_path, TransformParams(), git_commit="first")
    write_params(tmp_path, TransformParams(), git_commit="first")

    assert read_params(tmp_path)["git_commit"] == "first"


def test_array_reads_back_memory_mapped(tmp_path):
    array = np.arange(2 * 4 * 4, dtype=np.uint8).reshape(2, 4, 4)

    relpath = write_array(tmp_path, "1.2.3", array)

    assert relpath == "series/1.2.3.npy"
    loaded = read_array(tmp_path, "1.2.3")
    assert isinstance(loaded, np.memmap)
    np.testing.assert_array_equal(loaded, array)


def test_array_write_leaves_only_the_finished_file(tmp_path):
    write_array(tmp_path, "1.2.3", np.zeros((1, 4, 4), dtype=np.uint8))

    assert sorted(p.name for p in (tmp_path / "series").iterdir()) == ["1.2.3.npy"]


def test_index_round_trips_with_the_slice_order(tmp_path):
    index = pd.DataFrame(
        {"SeriesInstanceUID": ["1.2.3"], "n_kept": [2], "sop_order": [["9.1", "9.2"]], "status": ["ok"]}
    )

    write_index(tmp_path, index)

    loaded = read_index(tmp_path)
    assert loaded["sop_order"].map(list).tolist() == [["9.1", "9.2"]]
    assert loaded[["SeriesInstanceUID", "n_kept", "status"]].to_dict("records") == [
        {"SeriesInstanceUID": "1.2.3", "n_kept": 2, "status": "ok"}
    ]
