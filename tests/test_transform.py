import numpy as np
import pytest
from pydicom.uid import ExplicitVRLittleEndian

from rsna.data.transform import TransformParams, transform_series

AXIAL = [1, 0, 0, 0, 1, 0]  # normal (0, 0, 1)
SAGITTAL = [0, 1, 0, 0, 0, -1]  # normal (-1, 0, 0): position along it is -x


def write_slice(make_dicom, path, pixels, position, *, orientation=AXIAL, spacing=(1.0, 1.0), instance=1):
    return make_dicom(
        path,
        np.asarray(pixels, dtype=np.uint16),
        ExplicitVRLittleEndian,
        SOPInstanceUID=path.stem,
        ImagePositionPatient=list(position),
        ImageOrientationPatient=orientation,
        PixelSpacing=list(spacing),
        InstanceNumber=instance,
    )


def uniform(value, shape=(8, 8)):
    return np.full(shape, value)


def test_shuffled_slices_come_back_in_position_order(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(300), (0, 0, 3.0), instance=1),
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0), instance=2),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(250), (0, 0, 2.0), instance=3),
    ]

    array, record = transform_series(paths, TransformParams())

    assert record.sop_order == ("1.1", "1.2", "1.3")
    # 100 and 300 are p0.5 and p99.5; 250 -> 150 / 200 * 255 = 191.25.
    assert [int(array[i, 128, 128]) for i in range(3)] == [0, 191, 255]


def test_order_follows_the_slice_normal_not_a_patient_axis(tmp_path, make_dicom):
    paths = [
        write_slice(
            make_dicom, tmp_path / f"1.{x}.dcm", uniform(100 + x), (x, 5.0, 7.0), orientation=SAGITTAL
        )
        for x in (10, 30, 20)
    ]

    _, record = transform_series(paths, TransformParams())

    assert record.sop_order == ("1.30", "1.20", "1.10")
    assert record.order_key == "position"


def test_known_intensity_ramp_maps_to_hand_worked_uint8_values(tmp_path, make_dicom):
    # 65 536 pixels; p0.5 sits at sorted index 327.675 and p99.5 at 65 207.325, so both land
    # inside the runs of 100 and 1100.
    values = [50, 100, 350, 500, 1100, 2000]
    counts = [100, 1000, 31668, 31668, 1000, 100]
    pixels = np.repeat(values, counts).reshape(256, 256)
    path = write_slice(make_dicom, tmp_path / "1.1.dcm", pixels, (0, 0, 0))

    array, record = transform_series([path], TransformParams())

    assert (record.p_low_value, record.p_high_value) == (100.0, 1100.0)
    # (v - 100) / 1000 * 255, clipped: 50 -> 0, 350 -> 63.75, 500 -> 102, 2000 -> 255.
    expected = np.repeat([0, 0, 64, 102, 255, 255], counts).reshape(256, 256)
    np.testing.assert_array_equal(array[0], expected)


def test_non_square_pixel_spacing_keeps_the_aspect_in_millimetres(tmp_path, make_dicom):
    # 6 rows x 2.0 mm = 12 mm tall, 8 columns x 1.0 mm = 8 mm wide; 12 mm span 256 px.
    pixels = np.arange(48).reshape(6, 8) * 10
    path = write_slice(make_dicom, tmp_path / "1.1.dcm", pixels, (0, 0, 0), spacing=(2.0, 1.0))

    array, record = transform_series([path], TransformParams())

    assert (record.rows, record.columns) == (6, 8)
    assert (record.pixel_spacing_row, record.pixel_spacing_column) == (2.0, 1.0)
    assert record.mm_per_pixel == 0.046875  # 12 / 256
    assert (record.content_height, record.content_width) == (256, 171)  # 8 / 0.046875 = 170.67
    assert (record.pad_top, record.pad_left) == (0, 42)  # (256 - 171) // 2
    assert not array[:, :, :42].any()
    assert not array[:, :, 42 + 171 :].any()
    assert array[:, :, 42 : 42 + 171].max() == 255


@pytest.mark.parametrize(
    ("shape", "spacing"),
    [((8, 8), (1.0, 1.0)), ((300, 200), (0.5, 0.5)), ((20, 30), (0.4, 0.9)), ((256, 256), (1.0, 1.0))],
)
def test_output_is_always_uint8_slices_by_256_by_256(tmp_path, make_dicom, shape, spacing):
    rng = np.random.default_rng(0)
    paths = [
        write_slice(
            make_dicom, tmp_path / f"1.{z}.dcm", rng.integers(0, 4096, shape), (0, 0, z), spacing=spacing
        )
        for z in range(3)
    ]

    array, record = transform_series(paths, TransformParams())

    assert array.dtype == np.uint8
    assert array.shape == (3, 256, 256)
    assert (record.status, record.n_listed, record.n_decoded, record.n_kept) == ("ok", 3, 3, 3)


def test_an_axis_that_shrinks_is_averaged_while_the_other_enlarges(tmp_path, make_dicom):
    # 512 rows x 0.25 mm = 128 mm shrink to 128 px; 64 columns x 4.0 mm = 256 mm enlarge to 256 px.
    # Rows repeat 0, 0, 0, 1000: area averaging gives 250 per 4 rows (p0.5 = 0, p99.5 = 1000),
    # i.e. 63.75 -> 64; sampling would alias to 0 or 255.
    pixels = np.tile(np.array([[0], [0], [0], [1000]]), (128, 64))
    path = write_slice(make_dicom, tmp_path / "1.1.dcm", pixels, (0, 0, 0), spacing=(0.25, 4.0))

    array, record = transform_series([path], TransformParams())

    assert (record.content_height, record.content_width, record.pad_top) == (128, 256, 64)
    np.testing.assert_array_equal(array[0, 64:192], np.full((128, 256), 64))
