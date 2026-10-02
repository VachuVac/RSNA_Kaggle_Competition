import numpy as np
import pandas as pd
import pytest

from rsna.data.cache import write_array
from rsna.data.dataset import (
    SERIES_TYPES,
    StudyDataset,
    collate_studies,
    epoch_order,
    series_type,
    study_generator,
)
from rsna.data.tables import FINDINGS
from rsna.data.targets import labelled_only_targets

SIDE = 4  # px


def numbered(n_slices):
    # Slice i holds the value i everywhere, so a returned Slice names its index.
    return np.broadcast_to(np.arange(n_slices, dtype=np.uint8)[:, None, None], (n_slices, SIDE, SIDE)).copy()


def write_study_cache(tmp_path, series):
    """`series`: [(Study, Series, plane, fluid, n_slices, status)] -> (series table, index, dir)."""
    directory = tmp_path / "cache" / "v"
    rows, index = [], []
    for study, uid, plane, fluid, n, status in series:
        rows.append(
            {
                "split": "train",
                "StudyInstanceUID": study,
                "SeriesInstanceUID": uid,
                "Fluid_Sensitive": fluid,
                "Fat_Suppression": fluid,
                "Anatomical_Plane": plane,
            }
        )
        array = write_array(directory, uid, numbered(n)) if status == "ok" else None
        index.append(
            {
                "StudyInstanceUID": study,
                "SeriesInstanceUID": uid,
                "status": status,
                "n_kept": n if status == "ok" else 0,
                "array": array,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(index), directory


def targets_for(studies):
    table = pd.DataFrame({"StudyInstanceUID": studies, "Report": "r"})
    for i, finding in enumerate(FINDINGS):
        table[finding] = float(i % 2)
    return labelled_only_targets(table)


def dataset(tmp_path, series, **kwargs):
    table, index, directory = write_study_cache(tmp_path, series)
    studies = sorted({s[0] for s in series})
    kwargs = {"slices_per_series": 24, "max_series": 8} | kwargs
    return StudyDataset(studies, table, index, directory, targets_for(studies), **kwargs)


def test_series_type_numbers_plane_and_fluid_sensitivity():
    assert [series_type(p, f) for p in ("Sagittal", "Coronal", "Axial") for f in (0, 1)] == list(range(6))
    assert SERIES_TYPES == 6


def test_an_unknown_plane_has_no_series_type():
    with pytest.raises(ValueError, match="Oblique"):
        series_type("Oblique", 0)


def test_more_than_eight_series_are_chosen_one_per_type_then_by_slice_count(tmp_path):
    series = [
        ("A", "sag0-10", "Sagittal", 0, 10, "ok"),
        ("A", "sag0-20", "Sagittal", 0, 20, "ok"),
        ("A", "sag0-30", "Sagittal", 0, 30, "ok"),
        ("A", "sag0-40", "Sagittal", 0, 40, "ok"),
        ("A", "sag1-5", "Sagittal", 1, 5, "ok"),
        ("A", "sag1-6", "Sagittal", 1, 6, "ok"),
        ("A", "cor0-7", "Coronal", 0, 7, "ok"),
        ("A", "cor1-8", "Coronal", 1, 8, "ok"),
        ("A", "ax0-9", "Axial", 0, 9, "ok"),
        ("A", "ax1-3", "Axial", 1, 3, "ok"),
    ]

    item = dataset(tmp_path, series)[0, 0]

    assert item["series_ids"] == [
        "sag0-40", "sag1-6", "cor0-7", "cor1-8", "ax0-9", "ax1-3", "sag0-30", "sag0-20",
    ]  # fmt: skip
    assert item["series_type"].tolist() == [0, 1, 2, 3, 4, 5, 0, 0]


def test_eight_or_fewer_series_are_all_kept_in_type_order(tmp_path):
    series = [
        ("A", "ax1", "Axial", 1, 5, "ok"),
        ("A", "sag0-short", "Sagittal", 0, 5, "ok"),
        ("A", "sag0-long", "Sagittal", 0, 9, "ok"),
    ]

    item = dataset(tmp_path, series)[0, 0]

    assert item["series_ids"] == ["sag0-long", "sag0-short", "ax1"]


def test_series_that_are_not_ok_are_skipped(tmp_path):
    series = [("A", "good", "Sagittal", 0, 5, "ok"), ("A", "bad", "Coronal", 0, 0, "empty")]

    item = dataset(tmp_path, series)[0, 0]

    assert item["series_ids"] == ["good"]


def test_a_study_without_an_ok_series_is_left_out(tmp_path):
    series = [("A", "good", "Sagittal", 0, 5, "ok"), ("B", "bad", "Coronal", 0, 0, "empty")]

    assert dataset(tmp_path, series).studies == ["A"]


@pytest.mark.parametrize(
    ("n_slices", "expected"),
    [
        (24, list(range(24))),
        (47, list(range(0, 47, 2))),
        (12, [i // 2 for i in range(24)]),
        (1, [0] * 24),
    ],
)
def test_every_series_is_resampled_uniformly_to_24_slices(tmp_path, n_slices, expected):
    item = dataset(tmp_path, [("A", "s", "Sagittal", 0, n_slices, "ok")])[0, 0]

    assert item["series"][0, :, 0, 0].tolist() == expected


def test_a_study_item_is_uint8_series_with_types_targets_and_weights(tmp_path):
    series = [("A", "s1", "Sagittal", 0, 5, "ok"), ("A", "s2", "Axial", 1, 30, "ok")]

    item = dataset(tmp_path, series)[0, 0]

    assert item["study"] == "A"
    assert item["series"].dtype == np.uint8
    assert tuple(item["series"].shape) == (2, 24, SIDE, SIDE)
    assert item["targets"].tolist() == [0.0, 1.0] * 6
    assert item["weights"].tolist() == [1.0] * 12


def test_collated_studies_are_padded_to_the_most_series_with_a_mask(tmp_path):
    series = [
        ("A", "a1", "Sagittal", 0, 5, "ok"),
        ("B", "b1", "Sagittal", 0, 5, "ok"),
        ("B", "b2", "Coronal", 1, 5, "ok"),
    ]
    data = dataset(tmp_path, series)

    batch = collate_studies([data[0, 0], data[0, 1]])

    assert tuple(batch["series"].shape) == (2, 2, 24, SIDE, SIDE)
    assert batch["series_mask"].tolist() == [[True, False], [True, True]]
    assert batch["series_type"].tolist() == [[0, 0], [0, 3]]
    assert batch["series"][0, 1].sum().item() == 0
    assert tuple(batch["targets"].shape) == tuple(batch["weights"].shape) == (2, 12)
    assert batch["study"] == ["A", "B"]


def test_epoch_order_is_a_permutation_fixed_by_seed_and_epoch():
    order = epoch_order(50, seed=0, epoch=3)

    assert sorted(order) == list(range(50))
    assert epoch_order(50, seed=0, epoch=3) == order
    assert epoch_order(50, seed=0, epoch=4) != order
    assert epoch_order(50, seed=1, epoch=3) != order


def test_study_generator_draws_the_same_for_the_same_seed_epoch_and_study():
    draws = study_generator(0, 2, "1.2.3").random(4).tolist()

    assert study_generator(0, 2, "1.2.3").random(4).tolist() == draws
    assert study_generator(0, 2, "1.2.4").random(4).tolist() != draws
    assert study_generator(0, 3, "1.2.3").random(4).tolist() != draws
    assert study_generator(1, 2, "1.2.3").random(4).tolist() != draws
