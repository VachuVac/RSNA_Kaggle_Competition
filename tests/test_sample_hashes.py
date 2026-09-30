import hashlib

import numpy as np
import pandas as pd

from rsna.preprocess.sample_hashes import (
    array_hash,
    compare_hashes,
    format_hashes,
    hash_sample,
    parse_hashes,
    parse_versions,
)


def make_sample(tmp_path, make_raw_sample):
    return make_raw_sample(
        tmp_path / "raw-sample",
        {
            ("train", "1.1", "1.1.2"): [100, 200, 300],
            ("test", "2.1", "2.1.1"): [50, 60],
            ("train", "1.1", "1.1.1"): [7, 7],
        },
    )


def test_array_hash_covers_shape_then_bytes():
    array = np.array([[[1, 2]]], dtype=np.uint8)

    assert array_hash(array) == hashlib.sha256(b"1x1x2:\x01\x02").hexdigest()


def test_same_bytes_in_another_shape_hash_differently():
    array = np.arange(4, dtype=np.uint8)

    assert array_hash(array.reshape(1, 2, 2)) != array_hash(array.reshape(1, 4, 1))


def test_one_row_per_series_of_the_sample_sorted_by_series(tmp_path, make_raw_sample):
    hashes = hash_sample(make_sample(tmp_path, make_raw_sample))

    assert list(hashes["SeriesInstanceUID"]) == ["1.1.1", "1.1.2", "2.1.1"]
    assert list(hashes["status"]) == ["constant", "ok", "ok"]
    assert list(hashes["n_kept"]) == [2, 3, 2]


def test_series_without_an_array_has_an_empty_hash(tmp_path, make_raw_sample):
    hashes = hash_sample(make_sample(tmp_path, make_raw_sample)).set_index("SeriesInstanceUID")

    assert hashes.loc["1.1.1", "sha256"] == ""
    assert len(hashes.loc["1.1.2", "sha256"]) == 64


def test_hashes_survive_formatting_and_parsing(tmp_path, make_raw_sample):
    hashes = hash_sample(make_sample(tmp_path, make_raw_sample))

    text = format_hashes(hashes, {"numpy": "2.0.2", "opencv": "4.13.0"})

    assert text.startswith("# ")
    pd.testing.assert_frame_equal(parse_hashes(text), hashes)


def test_library_versions_survive_formatting_and_parsing():
    text = format_hashes(frame([["1.1", "ok", 3, "aa"]]), {"numpy": "2.0.2", "opencv": "4.13.0"})

    assert parse_versions(text) == {"numpy": "2.0.2", "opencv": "4.13.0"}


def frame(rows):
    return pd.DataFrame(rows, columns=["SeriesInstanceUID", "status", "n_kept", "sha256"])


def test_identical_hashes_have_no_differences():
    hashes = frame([["1.1", "ok", 3, "aa"], ["1.2", "constant", 2, ""]])

    assert compare_hashes(hashes, hashes.copy()) == []


def test_differences_name_changed_missing_and_extra_series():
    expected = frame([["1.1", "ok", 3, "aa"], ["1.2", "ok", 2, "bb"], ["1.3", "ok", 1, "cc"]])
    actual = frame([["1.1", "ok", 3, "aa"], ["1.2", "ok", 2, "bX"], ["1.4", "ok", 1, "dd"]])

    differences = compare_hashes(expected, actual)

    assert len(differences) == 3
    assert [d.split()[0] for d in differences] == ["1.2", "1.3", "1.4"]
