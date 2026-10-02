import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rsna.data.cache import (
    EXCLUDED_COLUMNS,
    copy_to_ram,
    read_array,
    read_index,
    read_params,
    resolve_version,
    version_dir,
    version_name,
    write_array,
    write_exclusions,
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


VERSION = "s256-mmpad-p005-995"


def make_version(cache, arrays=None, commit="abc123"):
    """A Cache version: `arrays` (`{Series: (S, H, W) uint8}`) and one `empty` Series."""
    if arrays is None:
        arrays = {"1.1": np.ones((2, 4, 4), np.uint8), "1.2": np.zeros((3, 4, 4), np.uint8)}
    directory = cache / VERSION
    write_params(directory, TransformParams(), git_commit=commit)
    rows = [{"SeriesInstanceUID": s, "array": write_array(directory, s, a)} for s, a in arrays.items()]
    rows.append({"SeriesInstanceUID": "1.9", "array": None})
    write_index(directory, pd.DataFrame(rows))
    write_exclusions(directory, pd.DataFrame(columns=list(EXCLUDED_COLUMNS)))
    return directory


def test_ram_copy_holds_every_array_and_both_tables(tmp_path):
    make_version(tmp_path / "disk")

    copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    ram = tmp_path / "ram" / VERSION
    np.testing.assert_array_equal(read_array(ram, "1.1"), np.ones((2, 4, 4), np.uint8))
    assert read_index(ram)["SeriesInstanceUID"].tolist() == ["1.1", "1.2", "1.9"]
    assert read_params(ram)["git_commit"] == "abc123"
    assert (ram / "excluded.parquet").is_file()


def test_ram_copy_reports_files_and_bytes(tmp_path):
    make_version(tmp_path / "disk", {"1.1": np.ones((2, 4, 4), np.uint8)})

    report = copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    assert report.files == 4  # params.json, index, exclusions, one array
    assert report.copied == 4
    assert report.bytes_copied == report.bytes_total > 32


def test_a_second_ram_copy_copies_nothing(tmp_path):
    make_version(tmp_path / "disk")
    copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    report = copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    assert (report.copied, report.bytes_copied) == (0, 0)


def test_a_ram_copy_replaces_a_file_of_another_size(tmp_path):
    make_version(tmp_path / "disk")
    copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)
    (tmp_path / "ram" / VERSION / "series" / "1.1.npy").write_bytes(b"truncated")

    report = copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    assert report.copied == 1
    np.testing.assert_array_equal(read_array(tmp_path / "ram" / VERSION, "1.1"), np.ones((2, 4, 4), np.uint8))


def test_resolver_returns_the_ram_version_after_a_complete_copy(tmp_path):
    make_version(tmp_path / "disk")
    copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    assert resolve_version(tmp_path / "disk", tmp_path / "ram", VERSION) == tmp_path / "ram" / VERSION


def test_resolver_falls_back_to_disk_with_a_warning_when_nothing_was_copied(tmp_path, caplog):
    make_version(tmp_path / "disk")

    with caplog.at_level(logging.WARNING):
        resolved = resolve_version(tmp_path / "disk", tmp_path / "ram", VERSION)

    assert resolved == tmp_path / "disk" / VERSION
    assert "copy_cache_to_ram" in caplog.text


def test_resolver_uses_disk_without_a_warning_where_there_is_no_ram_root(tmp_path, caplog):
    make_version(tmp_path / "disk")

    with caplog.at_level(logging.WARNING):
        resolved = resolve_version(tmp_path / "disk", None, VERSION)

    assert resolved == tmp_path / "disk" / VERSION
    assert caplog.text == ""


def test_resolver_falls_back_to_disk_when_a_copied_array_is_missing(tmp_path):
    make_version(tmp_path / "disk")
    copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)
    (tmp_path / "ram" / VERSION / "series" / "1.2.npy").unlink()

    assert resolve_version(tmp_path / "disk", tmp_path / "ram", VERSION) == tmp_path / "disk" / VERSION


def test_an_interrupted_ram_copy_is_not_complete(tmp_path):
    disk = make_version(tmp_path / "disk")
    copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)
    write_array(disk, "1.2", np.zeros((5, 4, 4), np.uint8))
    (disk / "series" / "1.2.npy").chmod(0)  # the second copy fails at this file

    with pytest.raises(PermissionError):
        copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    assert resolve_version(tmp_path / "disk", tmp_path / "ram", VERSION) == disk


def test_resolver_falls_back_to_disk_when_the_disk_version_was_rebuilt(tmp_path):
    make_version(tmp_path / "disk", commit="first")
    copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)
    (tmp_path / "disk" / VERSION / "params.json").unlink()
    make_version(tmp_path / "disk", commit="second")

    assert resolve_version(tmp_path / "disk", tmp_path / "ram", VERSION) == tmp_path / "disk" / VERSION


def test_ram_copy_refuses_a_version_larger_than_the_free_space(tmp_path, monkeypatch):
    make_version(tmp_path / "disk")
    monkeypatch.setattr(
        "rsna.data.cache.shutil.disk_usage", lambda _: SimpleNamespace(total=100, used=90, free=10)
    )

    with pytest.raises(OSError, match="free"):
        copy_to_ram(tmp_path / "disk", tmp_path / "ram", VERSION)

    assert not (tmp_path / "ram" / VERSION / "series").exists()
