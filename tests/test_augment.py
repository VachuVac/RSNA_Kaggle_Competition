import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from rsna.data.cache import write_array
from rsna.data.dataset import Augmentation, StudyDataset, collate_studies
from rsna.data.tables import FINDINGS
from rsna.data.targets import labelled_only_targets
from rsna.preprocess.series_headers import IOP_COLUMNS
from rsna.train.augment import augment
from rsna.train.inputs import MEAN, STD, to_model_input

K = 24
SIDE = 4  # px
MIRROR_ONLY = Augmentation(
    mirror_p=1.0, slice_jitter=0, affine_p=0.0, rotate_deg=15.0, scale=0.1, shift=0.1,
    intensity_p=0.0, brightness=0.2, contrast=0.2, dropout_p=0.0, dropout_holes=4, dropout_size=(0.04, 0.12),
)  # fmt: skip
# ImageOrientationPatient (row direction, column direction) per plane, as in the real headers.
ORIENTATION = {
    "Sagittal": [0, 1, 0, 0, 0, -1],  # normal along patient x: mirror reverses the Slice order
    "Coronal": [1, 0, 0, 0, 0, -1],  # rows along patient x: mirror flips the columns
    "Axial": [1, 0, 0, 0, 1, 0],
}


def slice_and_column_numbers(n_slices):
    # Value 10 * Slice + column: a returned pixel names both its Slice and its column.
    values = 10 * np.arange(n_slices)[:, None, None] + np.arange(SIDE)[None, None, :]
    return np.broadcast_to(values, (n_slices, SIDE, SIDE)).astype(np.uint8).copy()


def mirrored_study(tmp_path, planes, with_headers=True, augmentation=MIRROR_ONLY):
    """Study "A" with one 24-Slice Series per plane -> its augmented Series as integer values."""
    directory = tmp_path / "cache"
    table, index, headers = [], [], []
    for plane in planes:
        uid = f"A.{plane}"
        table.append(["train", "A", uid, 0, 0, plane])
        index.append(["A", uid, "ok", K, write_array(directory, uid, slice_and_column_numbers(K))])
        headers.append([uid, *ORIENTATION[plane]])
    series_table = pd.DataFrame(
        table,
        columns=[
            "split",
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "Fluid_Sensitive",
            "Fat_Suppression",
            "Anatomical_Plane",
        ],
    )
    cache_index = pd.DataFrame(
        index, columns=["StudyInstanceUID", "SeriesInstanceUID", "status", "n_kept", "array"]
    )
    header_table = pd.DataFrame(headers if with_headers else [], columns=["SeriesInstanceUID", *IOP_COLUMNS])
    study_table = pd.DataFrame({"StudyInstanceUID": ["A"], "Report": "r"} | dict.fromkeys(FINDINGS, 1.0))
    data = StudyDataset(
        ["A"], series_table, cache_index, directory, labelled_only_targets(study_table),
        slices_per_series=K, max_series=8, seed=0, augment=augmentation, headers=header_table,
    )  # fmt: skip
    item = data[0, 0]
    batch = collate_studies([item])
    out = to_model_input(batch["series"], batch)
    values = torch.round((out * STD + MEAN) * 255).to(torch.int64)[0]  # (N, K, H, W)
    return dict(zip(item["series_ids"], values, strict=True))


def test_a_series_whose_normal_runs_along_patient_x_has_its_slice_order_reversed(tmp_path):
    series = mirrored_study(tmp_path, ["Sagittal"])["A.Sagittal"]

    assert series[:, 0, 0].tolist() == [10 * k for k in reversed(range(K))]
    assert series[0, 0].tolist() == [230, 231, 232, 233]


def test_a_series_whose_rows_run_along_patient_x_has_its_columns_flipped(tmp_path):
    series = mirrored_study(tmp_path, ["Coronal"])["A.Coronal"]

    assert series[:, 0, 0].tolist() == [10 * k + 3 for k in range(K)]
    assert series[5, 2].tolist() == [53, 52, 51, 50]


def test_every_series_of_a_mirrored_study_is_mirrored(tmp_path):
    study = mirrored_study(tmp_path, ["Sagittal", "Coronal", "Axial"])

    assert study["A.Sagittal"][0, 0, 0].item() == 230
    assert study["A.Coronal"][0, 0, 0].item() == 3
    assert study["A.Axial"][0, 0, 0].item() == 3


def test_a_study_without_headers_is_never_mirrored(tmp_path):
    study = mirrored_study(tmp_path, ["Sagittal", "Coronal"], with_headers=False)

    assert study["A.Sagittal"][1, 0].tolist() == [10, 11, 12, 13]
    assert study["A.Coronal"][1, 0].tolist() == [10, 11, 12, 13]


def test_a_mirror_probability_of_zero_mirrors_nothing(tmp_path):
    study = mirrored_study(tmp_path, ["Coronal"], augmentation=dataclasses.replace(MIRROR_ONLY, mirror_p=0.0))

    assert study["A.Coronal"][1, 0].tolist() == [10, 11, 12, 13]


def params(n=1, **values):
    """Identity parameters for one Study with `n` Series, overridden by `values`."""
    base = {
        "mirror_axis": torch.full((1, n), -1, dtype=torch.int64),
        "affine": torch.tensor([[0.0, 1.0, 0.0, 0.0]] * n).reshape(1, n, 4),
        "intensity": torch.tensor([[0.0, 1.0]] * n).reshape(1, n, 2),
        "dropout": torch.zeros((1, n, 4, 4)),
    }
    return base | {
        key: torch.tensor(value, dtype=base[key].dtype).reshape(base[key].shape)
        for key, value in values.items()
    }


def image(values):
    # One Study, one Series, two identical Slices of the 4 x 4 `values`, in [0, 1].
    return torch.tensor(values, dtype=torch.float32).expand(1, 1, 2, SIDE, SIDE) / 16


GRID = [[r * 4 + c for c in range(SIDE)] for r in range(SIDE)]


def test_identity_parameters_leave_the_series_unchanged():
    x = image(GRID)

    assert augment(x, params()).equal(x)


def test_a_half_turn_rotates_the_image_by_180_degrees():
    out = augment(image(GRID), params(affine=[180.0, 1.0, 0.0, 0.0]))

    assert torch.round(out * 16)[0, 0, 0].tolist() == [[15 - v for v in row] for row in GRID]


def test_a_positive_shift_moves_the_content_right_and_down_with_zero_fill():
    out = augment(image(GRID), params(affine=[0.0, 1.0, 0.25, 0.25]))

    assert torch.round(out * 16)[0, 0, 1].tolist() == [
        [0, 0, 0, 0],
        [0, 0, 1, 2],
        [0, 4, 5, 6],
        [0, 8, 9, 10],
    ]


def test_brightness_and_contrast_scale_shift_and_clip_intensities():
    x = torch.tensor([0.0, 0.25, 0.5, 1.0]).reshape(1, 1, 1, 1, 4).expand(1, 1, 2, 4, 4)

    out = augment(x, params(intensity=[0.1, 1.5]))

    assert out[0, 0, 1, 2].tolist() == pytest.approx([0.1, 0.475, 0.85, 1.0])


def test_coarse_dropout_zeroes_its_boxes_on_every_slice():
    x = torch.ones((1, 1, 2, SIDE, SIDE))
    boxes = [[0.0, 0.5, 0.5, 0.5], [0.75, 0.0, 0.25, 0.25], [0, 0, 0, 0], [0, 0, 0, 0]]  # (y0, x0, h, w)

    out = augment(x, params(dropout=boxes))

    expected = [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]]
    assert out[0, 0, 0].tolist() == expected
    assert out[0, 0, 1].tolist() == expected


def test_only_the_series_with_a_mirror_axis_is_flipped():
    x = image(GRID).expand(1, 2, 2, SIDE, SIDE)

    out = augment(x, params(n=2, mirror_axis=[2, -1]))

    assert (out * 16)[0, 0, 0, 0].tolist() == [3, 2, 1, 0]
    assert (out * 16)[0, 1, 0, 0].tolist() == [0, 1, 2, 3]


def test_bf16_autocast_does_not_change_the_augmentation():
    x = torch.linspace(0, 1, 64 * 64).reshape(1, 1, 1, 64, 64)
    oblique = params(affine=[7.0, 1.03, 0.013, -0.021])
    exact = augment(x, oblique)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = augment(x, oblique)

    assert out.dtype == torch.float32
    assert torch.equal(out, exact)


def test_brightness_leaves_the_zero_fill_of_a_shift_black():
    out = augment(
        torch.ones((1, 1, 2, SIDE, SIDE)), params(affine=[0.0, 1.0, 0.25, 0.25], intensity=[0.1, 1.0])
    )

    assert out[0, 0, 0, 0].tolist() == [0.0, 0.0, 0.0, 0.0]
