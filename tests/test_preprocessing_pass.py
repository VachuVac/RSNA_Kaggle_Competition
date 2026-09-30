import logging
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
from rsna.preprocess.preprocessing_pass import PassAbortedError, run_pass, verify_cache
from rsna.preprocess.raw_sample import read_index, sample_dir

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preprocess.py"
# (split, Study, Series): Slice count
SERIES = {("train", "1", "1.1"): 3, ("train", "1", "1.2"): 2, ("test", "9", "9.1"): 2}
# (split, Study, Series, SOP) of Slices that are not DICOM: 1.2 loses one, 2.1 has none left.
UNDECODABLE = [("train", "1", "1.2", "1.2.x"), ("train", "2", "2.1", "2.1.x")]
VALUES = (100, 250, 300)  # stored value of every pixel of the z-th Slice


def write_raw_data(raw, make_dicom, series=SERIES, undecodable=UNDECODABLE):
    for (split, study, uid), n in series.items():
        for z in range(n):
            sop = f"{uid}.{z}"
            make_dicom(
                slice_path(raw, split, study, uid, sop),
                np.full((6, 8), VALUES[z]),
                ExplicitVRLittleEndian,
                SOPInstanceUID=sop,
                ImagePositionPatient=[0, 0, float(n - z)],
                ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
                PixelSpacing=[1.0, 1.0],
                InstanceNumber=z + 1,
            )
    for split, study, uid, sop in undecodable:
        path = slice_path(raw, split, study, uid, sop)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not DICOM")
    return build_manifest(raw)


def run(manifest, tmp_path, cache_dir="cache", **kwargs):
    return run_pass(manifest, tmp_path / "raw", tmp_path / cache_dir, TransformParams(), **kwargs)


def test_pass_writes_one_array_per_series_that_keeps_slices(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run(manifest, tmp_path).directory

    assert sorted(p.name for p in (directory / "series").iterdir()) == ["1.1.npy", "1.2.npy", "9.1.npy"]


def test_pass_index_holds_the_series_records(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run(manifest, tmp_path).directory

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
    assert index.loc["1.2", ["n_listed", "n_kept", "excluded_decode_error"]].tolist() == [3, 2, 1]


def test_pass_index_carries_the_kept_slice_geometry_counts(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run(manifest, tmp_path).directory

    row = cache.read_index(directory).set_index("SeriesInstanceUID").loc["1.1"]
    columns = [
        "kept_other_shape",
        "kept_without_position",
        "kept_without_orientation",
        "kept_without_spacing",
    ]
    assert row[columns].tolist() == [0, 0, 0, 0]


def test_an_empty_series_is_indexed_without_an_array(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run(manifest, tmp_path).directory

    row = cache.read_index(directory).set_index("SeriesInstanceUID").loc["2.1"]
    assert (row["status"], row["order_key"], row["array"]) == ("empty", "none", None)


def test_excluded_slices_are_readable_through_the_cache(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run(manifest, tmp_path).directory

    excluded = cache.read_exclusions(directory).sort_values("SOPInstanceUID")
    assert excluded[["SeriesInstanceUID", "SOPInstanceUID", "reason"]].to_numpy().tolist() == [
        ["1.2", "1.2.x", "decode_error"],
        ["2.1", "2.1.x", "decode_error"],
    ]
    assert excluded["message"].str.len().gt(0).all()


def test_pass_arrays_read_back_memory_mapped(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run(manifest, tmp_path).directory

    array = cache.read_array(directory, "1.1")
    assert isinstance(array, np.memmap)
    assert (array.shape, array.dtype) == ((3, 256, 256), np.uint8)
    # Slices 300, 250, 100 in position order; p0.5 = 100, p99.5 = 300; 150 / 200 * 255 = 191.25.
    assert [int(array[i, 128, 128]) for i in range(3)] == [255, 191, 0]


def test_pass_writes_the_version_directory_named_from_the_parameters(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    directory = run(manifest, tmp_path, git_commit="abc").directory

    assert directory == tmp_path / "cache" / "s256-mmpad-p005-995"
    assert cache.read_params(directory)["git_commit"] == "abc"


def test_pass_ignores_manifest_rows_outside_the_raw_data_layout(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    reference = manifest.iloc[:1].assign(split="reference", SeriesInstanceUID="r", relpath="reference/x.dcm")

    directory = run(pd.concat([manifest, reference]), tmp_path).directory

    assert sorted(cache.read_index(directory)["SeriesInstanceUID"]) == ["1.1", "1.2", "2.1", "9.1"]


def test_second_run_writes_nothing_new_and_yields_the_same_index(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    first_index = cache.read_index(run(manifest, tmp_path, workers=2).directory)

    result = run(manifest, tmp_path, workers=2)

    assert (result.processed, result.skipped) == (0, 4)
    index = cache.read_index(result.directory)
    assert index["SeriesInstanceUID"].tolist() == ["9.1", "1.1", "1.2", "2.1"]
    pd.testing.assert_frame_equal(index, first_index)


def test_interrupted_then_resumed_run_gives_the_complete_tables(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    uninterrupted = run(manifest, tmp_path, cache_dir="whole").directory

    run(manifest, tmp_path, limit=1)
    resumed = run(manifest, tmp_path, workers=2)

    assert resumed.skipped == 1
    assert cache.read_index(resumed.directory)["SeriesInstanceUID"].tolist() == ["9.1", "1.1", "1.2", "2.1"]
    assert cache.read_exclusions(resumed.directory)["SOPInstanceUID"].tolist() == ["1.2.x", "2.1.x"]
    pd.testing.assert_frame_equal(cache.read_index(resumed.directory), cache.read_index(uninterrupted))
    pd.testing.assert_frame_equal(
        cache.read_exclusions(resumed.directory), cache.read_exclusions(uninterrupted)
    )


def test_leftover_temporary_files_are_not_finished_series(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    directory = cache.version_dir(tmp_path / "cache", TransformParams())
    for leftover in (directory / "series" / "1.1.npy.tmp", directory / "records" / "1.1.json.tmp"):
        leftover.parent.mkdir(parents=True, exist_ok=True)
        leftover.write_bytes(b"truncated")

    result = run(manifest, tmp_path)

    assert result.processed == 4
    assert cache.read_array(directory, "1.1").shape == (3, 256, 256)


def test_more_than_one_percent_failing_series_aborts_without_tables(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    slice_path(tmp_path / "raw", "train", "1", "1.1", "1.1.0").unlink()  # unreachable, not undecodable

    with pytest.raises(PassAbortedError, match="1 of 4"):
        run(manifest, tmp_path)

    directory = cache.version_dir(tmp_path / "cache", TransformParams())
    assert not (directory / cache.INDEX_FILE).exists()
    assert not (directory / cache.EXCLUDED_FILE).exists()


def test_a_systemic_failure_stops_the_run_before_the_remaining_series(tmp_path, make_dicom):
    series = {("train", "1", f"1.{n}"): 2 for n in range(100, 200)}
    manifest = write_raw_data(tmp_path / "raw", make_dicom, series=series, undecodable=[])
    for n in (100, 101):  # the first two in identifier order; two of 100 is over 1 %
        slice_path(tmp_path / "raw", "train", "1", f"1.{n}", f"1.{n}.0").unlink()

    with pytest.raises(PassAbortedError):
        run(manifest, tmp_path)

    assert cache.finished_series(cache.version_dir(tmp_path / "cache", TransformParams())) == set()


def test_at_most_one_percent_failing_series_completes_with_them_failed(tmp_path, make_dicom):
    series = {("train", "1", f"1.{n}"): 2 for n in range(100)}
    manifest = write_raw_data(tmp_path / "raw", make_dicom, series=series, undecodable=[])
    slice_path(tmp_path / "raw", "train", "1", "1.7", "1.7.0").unlink()

    result = run(manifest, tmp_path, workers=2)

    index = cache.read_index(result.directory)
    assert result.failed == 1
    assert index.loc[index["status"] == "failed", "SeriesInstanceUID"].tolist() == ["1.7"]
    assert index["status"].value_counts().to_dict() == {"ok": 99, "failed": 1}


def test_a_failed_series_is_retried_by_the_next_run(tmp_path, make_dicom):
    series = {("train", "1", f"1.{n}"): 2 for n in range(100)}
    manifest = write_raw_data(tmp_path / "raw", make_dicom, series=series, undecodable=[])
    missing = slice_path(tmp_path / "raw", "train", "1", "1.7", "1.7.0")
    moved = missing.rename(tmp_path / "moved.dcm")
    run(manifest, tmp_path)
    moved.rename(missing)

    result = run(manifest, tmp_path)

    assert (result.processed, result.failed) == (1, 0)
    assert set(cache.read_index(result.directory)["status"]) == {"ok"}


def test_series_recorded_from_another_manifest_stay_out_of_the_index(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    run(manifest, tmp_path)

    result = run(manifest[manifest["split"] == "train"], tmp_path)

    assert cache.read_index(result.directory)["SeriesInstanceUID"].tolist() == ["1.1", "1.2", "2.1"]


def test_limit_processes_exactly_n_series(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    result = run(manifest, tmp_path, limit=2)

    assert result.processed == 2
    assert cache.read_index(result.directory)["SeriesInstanceUID"].tolist() == ["9.1", "1.1"]


def test_limit_counts_only_series_not_yet_in_the_cache(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)
    run(manifest, tmp_path, limit=2)

    result = run(manifest, tmp_path, limit=1)

    assert cache.read_index(result.directory)["SeriesInstanceUID"].tolist() == ["9.1", "1.1", "1.2"]


def test_split_filter_processes_only_that_split(tmp_path, make_dicom):
    manifest = write_raw_data(tmp_path / "raw", make_dicom)

    result = run(manifest, tmp_path, split="test")

    assert cache.read_index(result.directory)["SeriesInstanceUID"].tolist() == ["9.1"]


# Every Series of write_raw_data, the empty 2.1 included, as the Series table lists it.
TABLE = [("train", "1", "1.1"), ("train", "1", "1.2"), ("train", "2", "2.1"), ("test", "9", "9.1")]


def series_table(rows=TABLE):
    return pd.DataFrame(rows, columns=["split", "StudyInstanceUID", "SeriesInstanceUID"])


def test_a_complete_cache_verifies_clean(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory

    report = verify_cache(directory, series_table())

    assert report.ok
    assert (report.missing_series, report.extra_series) == ([], [])
    assert (report.ok_without_array, report.shape_mismatches) == ([], [])


def test_series_in_table_but_not_in_the_index_is_missing(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory

    report = verify_cache(directory, series_table([*TABLE, ("train", "3", "3.1")]))

    assert report.missing_series == [("train", "3", "3.1")]
    assert not report.ok


def test_series_in_the_index_but_not_in_table_is_extra_and_not_blocking(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory

    report = verify_cache(directory, series_table(TABLE[1:]))

    assert report.extra_series == [("train", "1", "1.1")]
    assert report.ok


def test_an_ok_series_whose_array_is_gone_is_reported(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    cache.array_path(directory, "1.2").unlink()

    report = verify_cache(directory, series_table())

    assert report.ok_without_array == [("train", "1", "1.2")]
    assert not report.ok


def test_an_array_whose_shape_disagrees_with_the_index_is_reported(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    cache.write_array(directory, "1.1", np.zeros((2, 256, 256), np.uint8))  # the index says 3 Slices

    report = verify_cache(directory, series_table())

    assert [series_id for series_id, _ in report.shape_mismatches] == [("train", "1", "1.1")]
    assert not report.ok


def test_an_array_whose_dtype_disagrees_with_the_index_is_reported(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    cache.write_array(directory, "9.1", np.zeros((2, 256, 256), np.float32))

    report = verify_cache(directory, series_table())

    assert [series_id for series_id, _ in report.shape_mismatches] == [("test", "9", "9.1")]
    assert not report.ok


def test_an_unreadable_array_is_reported(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    cache.array_path(directory, "1.1").write_bytes(b"not an array")

    report = verify_cache(directory, series_table())

    assert [series_id for series_id, _ in report.shape_mismatches] == [("train", "1", "1.1")]
    assert not report.ok


def test_geometry_counts_absent_from_the_index_are_not_recorded_rather_than_zero(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    cache.write_index(directory, cache.read_index(directory).drop(columns=["kept_other_shape"]))

    report = verify_cache(directory, series_table())

    assert report.odd_geometry["other shape"] is None
    assert "other shape not recorded" in report.format()


def test_verification_counts_statuses_exclusion_reasons_and_order_keys(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory

    report = verify_cache(directory, series_table())

    assert report.statuses == {"ok": 3, "empty": 1}
    assert report.exclusion_reasons == {"decode_error": 2}
    assert report.order_keys == {"position": 3, "none": 1}


def test_failed_series_are_listed_with_their_error(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    failed = {"split": "train", "StudyInstanceUID": "3", "SeriesInstanceUID": "3.1", "status": "failed",
              "error": "OSError('share dropped')"}  # fmt: skip
    cache.write_index(directory, pd.concat([cache.read_index(directory), pd.DataFrame([failed])]))

    report = verify_cache(directory, series_table([*TABLE, ("train", "3", "3.1")]))

    assert report.failed_series == [(("train", "3", "3.1"), "OSError('share dropped')")]
    assert "failed Series: 1 (20.00% of the index)" in report.format()  # 1 of 5 indexed


def test_a_failed_series_does_not_fail_the_verdict(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    failed = {"split": "train", "StudyInstanceUID": "3", "SeriesInstanceUID": "3.1", "status": "failed",
              "error": "OSError('share dropped')"}  # fmt: skip
    cache.write_index(directory, pd.concat([cache.read_index(directory), pd.DataFrame([failed])]))

    report = verify_cache(directory, series_table([*TABLE, ("train", "3", "3.1")]))

    assert report.ok


def test_verification_sums_kept_slices_with_odd_geometry(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    index = cache.read_index(directory).set_index("SeriesInstanceUID")
    index.loc["1.1", "kept_other_shape"] = 2
    index.loc["1.2", "kept_other_shape"] = 1
    index.loc["9.1", "kept_without_spacing"] = 2
    cache.write_index(directory, index.reset_index())

    report = verify_cache(directory, series_table())

    # Per kind: kept Slices, then Series with any.
    assert report.odd_geometry == {
        "other shape": (3, 2),
        "without position": (0, 0),
        "without orientation": (0, 0),
        "without spacing": (2, 1),
    }


def test_verification_report_formats_the_headline_numbers(tmp_path, make_dicom):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory

    text = verify_cache(directory, series_table([*TABLE, ("train", "3", "3.1")])).format()

    assert "Series in table but missing from the index: 1" in text
    assert "train/3/3.1" in text
    assert "status: ok 3, empty 1" in text
    assert "excluded Slices by reason: decode_error 2" in text
    assert "order keys: position 3, none 1" in text
    assert "kept Slices with odd geometry: other shape 0 in 0 Series," in text
    assert text.endswith("verdict: FAILED (missing Series)")


def script(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)


def test_script_runs_the_pass_from_the_profile_and_logs_to_a_file(tmp_path, make_dicom, synthetic_paths_yaml):
    write_manifest(write_raw_data(tmp_path / "raw", make_dicom), tmp_path / "cache" / MANIFEST_FILE)
    log_file = tmp_path / "logs" / "preprocess.log"

    result = script(
        "--profile", "synthetic", "--paths", str(synthetic_paths_yaml), "--workers", "2",
        "--log-file", str(log_file),
    )  # fmt: skip

    assert result.returncode == 0, result.stderr
    assert len(cache.read_index(tmp_path / "cache" / "s256-mmpad-p005-995")) == 4
    assert log_file.stat().st_size > 0


def test_script_exits_non_zero_when_the_pass_aborts(tmp_path, make_dicom, synthetic_paths_yaml):
    write_manifest(write_raw_data(tmp_path / "raw", make_dicom), tmp_path / "cache" / MANIFEST_FILE)
    slice_path(tmp_path / "raw", "train", "1", "1.1", "1.1.0").unlink()

    result = script("--profile", "synthetic", "--paths", str(synthetic_paths_yaml), "--workers", "1")

    assert result.returncode == 1
    assert not (tmp_path / "cache" / "s256-mmpad-p005-995" / cache.INDEX_FILE).exists()


def write_series_tables(tables, rows=TABLE):
    tables.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train_series.csv"), ("test", "test_series.csv")):
        chosen = [(study, series) for s, study, series in rows if s == split]
        pd.DataFrame(chosen, columns=["StudyInstanceUID", "SeriesInstanceUID"]).to_csv(
            tables / name, index=False
        )


def test_script_verify_exits_zero_on_a_complete_cache(tmp_path, make_dicom, synthetic_paths_yaml):
    run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path)
    write_series_tables(tmp_path / "cache" / "tables")

    result = script("--profile", "synthetic", "--paths", str(synthetic_paths_yaml), "--verify")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "verdict: OK" in result.stdout


def test_script_verify_exits_one_on_a_missing_series(tmp_path, make_dicom, synthetic_paths_yaml):
    run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path)
    write_series_tables(tmp_path / "cache" / "tables", [*TABLE, ("train", "3", "3.1")])

    result = script("--profile", "synthetic", "--paths", str(synthetic_paths_yaml), "--verify")

    assert result.returncode == 1
    assert "train/3/3.1" in result.stdout


def test_script_verify_exits_one_on_an_ok_series_without_an_array(tmp_path, make_dicom, synthetic_paths_yaml):
    directory = run(write_raw_data(tmp_path / "raw", make_dicom), tmp_path).directory
    cache.array_path(directory, "9.1").unlink()
    write_series_tables(tmp_path / "cache" / "tables")

    result = script("--profile", "synthetic", "--paths", str(synthetic_paths_yaml), "--verify")

    assert result.returncode == 1


def test_script_verify_exits_two_without_an_index(tmp_path, synthetic_paths_yaml):
    write_series_tables(tmp_path / "cache" / "tables")

    result = script("--profile", "synthetic", "--paths", str(synthetic_paths_yaml), "--verify")

    assert result.returncode == 2


def test_script_help_documents_every_flag():
    result = script("--help")

    assert result.returncode == 0
    for flag in ("--raw-root", "--manifest", "--cache-root", "--split", "--limit", "--workers", "--threads",
                 "--log-file", "--verify", "--profile", "--paths"):  # fmt: skip
        assert flag in result.stdout


@pytest.mark.slow
def test_pass_over_the_raw_data_sample_keeps_every_series(tmp_path):
    sample = sample_dir(load_paths("container").cache)
    if not sample.is_dir():
        pytest.skip(f"no Raw Data sample at {sample}")

    result = run_pass(read_index(sample), sample, tmp_path / "cache", TransformParams(), workers=2, threads=4)

    index = cache.read_index(result.directory)
    # Shown with --log-cli-level=INFO: the sample's odd-case counts.
    logging.getLogger(__name__).info(
        "statuses %s; order keys %s; excluded %s",
        index["status"].value_counts().to_dict(),
        index["order_key"].value_counts().to_dict(),
        cache.read_exclusions(result.directory)["reason"].value_counts().to_dict(),
    )
    assert len(index) > 0
    assert result.failed == 0
    ok = index[index["status"] == "ok"]
    assert len(ok) > 0
    for series, n_kept in zip(ok["SeriesInstanceUID"], ok["n_kept"], strict=True):
        assert cache.read_array(result.directory, series).shape == (n_kept, 256, 256)
