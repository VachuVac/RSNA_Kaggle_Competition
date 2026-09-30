import logging
from collections import Counter

import numpy as np
import pytest
from pydicom.uid import ExplicitVRLittleEndian

from rsna.config import load_paths
from rsna.data.raw import SPLIT_DIRS, slice_path
from rsna.data.transform import EXCLUSION_REASONS, TransformParams, transform_series
from rsna.preprocess.manifest import SERIES_KEY
from rsna.preprocess.raw_sample import read_index, sample_dir

AXIAL = [1, 0, 0, 0, 1, 0]  # normal (0, 0, 1)
SAGITTAL = [0, 1, 0, 0, 0, -1]  # normal (-1, 0, 0): position along it is -x
CORONAL = [1, 0, 0, 0, 0, -1]  # normal (0, 1, 0): 90° from AXIAL


def write_slice(
    make_dicom, path, pixels, position, *, orientation=AXIAL, spacing=(1.0, 1.0), instance=1, **tags
):
    # A geometry argument or instance of None leaves that tag out; `tags` sets more elements.
    geometry = {
        "ImagePositionPatient": None if position is None else list(position),
        "ImageOrientationPatient": orientation,
        "PixelSpacing": None if spacing is None else list(spacing),
        "InstanceNumber": instance,
    }
    return make_dicom(
        path,
        np.asarray(pixels, dtype=np.uint16),
        ExplicitVRLittleEndian,
        SOPInstanceUID=path.stem,
        **{k: v for k, v in geometry.items() if v is not None},
        **tags,
    )


def uniform(value, shape=(8, 8)):
    return np.full(shape, value)


def reasons(record):
    return [(e.sop, e.reason) for e in record.exclusions]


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


def test_a_slice_of_another_plane_is_excluded_as_off_plane(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(300), (0, 0, 2.0)),
        write_slice(make_dicom, tmp_path / "1.9.dcm", uniform(200), (0, 0, 1.5), orientation=CORONAL),
    ]

    array, record = transform_series(paths, TransformParams())

    assert record.sop_order == ("1.1", "1.2")
    assert array.shape == (2, 256, 256)
    assert (record.n_listed, record.n_decoded, record.n_kept, record.excluded_off_plane) == (3, 3, 2, 1)
    assert reasons(record) == [("1.9", "off_plane")]


def test_a_slice_within_the_orientation_tolerance_is_kept(tmp_path, make_dicom):
    # Row direction turned 0.5° about the column axis: the normal moves 0.5°.
    c, s = np.cos(np.radians(0.5)), np.sin(np.radians(0.5))
    tilted = [c, 0, s, 0, 1, 0]
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(300), (0, 0, 2.0)),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(200), (0, 0, 3.0), orientation=tilted),
    ]

    _, record = transform_series(paths, TransformParams())

    assert (record.n_kept, record.excluded_off_plane) == (3, 0)


def test_a_repeated_position_keeps_the_first_and_counts_one_duplicate(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0), instance=1),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(200), (0, 0, 2.0), instance=3),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(300), (0, 0, 2.0), instance=2),
    ]

    array, record = transform_series(paths, TransformParams())

    assert record.sop_order == ("1.1", "1.2")
    assert (record.n_kept, record.excluded_duplicate_position) == (2, 1)
    assert reasons(record) == [("1.3", "duplicate_position")]
    # p0.5 / p99.5 over the kept Slices only: 100 and 300.
    assert [int(array[i, 128, 128]) for i in range(2)] == [0, 255]


def test_a_slice_of_another_shape_is_resized_into_the_same_content(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100, (8, 8)), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(300, (8, 8)), (0, 0, 2.0)),
        write_slice(
            make_dicom, tmp_path / "1.3.dcm", uniform(200, (16, 16)), (0, 0, 3.0), spacing=(0.5, 0.5)
        ),
    ]

    array, record = transform_series(paths, TransformParams())

    assert (record.rows, record.columns, record.n_kept) == (8, 8, 3)
    # 100 / 200 * 255 = 127.5 -> 128 over the whole square: the odd Slice is not lost or padded.
    np.testing.assert_array_equal(array[2], np.full((256, 256), 128))


def test_a_kept_slice_of_another_shape_is_counted(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100, (8, 8)), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(300, (8, 8)), (0, 0, 2.0)),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(200, (16, 8)), (0, 0, 3.0)),
    ]

    _, record = transform_series(paths, TransformParams())

    assert record.kept_other_shape == 1


def test_kept_slices_without_geometry_tags_are_counted_per_tag(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0), instance=1),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(200), None, instance=2),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(300), None, orientation=None, instance=3),
        write_slice(make_dicom, tmp_path / "1.4.dcm", uniform(400), (0, 0, 4.0), spacing=None, instance=4),
    ]

    _, record = transform_series(paths, TransformParams())

    assert record.n_kept == 4
    assert (record.kept_without_position, record.kept_without_orientation, record.kept_without_spacing) == (
        2,
        1,
        1,
    )


def test_excluded_slices_are_not_counted_as_odd_geometry(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(300), (0, 0, 2.0)),
        # Off-plane and of another shape: excluded, so not a kept Slice of another shape.
        write_slice(
            make_dicom, tmp_path / "1.3.dcm", uniform(200, (16, 8)), (0, 0, 3.0), orientation=CORONAL
        ),
    ]

    _, record = transform_series(paths, TransformParams())

    assert reasons(record) == [("1.3", "off_plane")]
    assert record.kept_other_shape == 0


def test_an_empty_series_counts_no_odd_geometry(tmp_path):
    path = tmp_path / "1.1.dcm"
    path.write_bytes(b"not DICOM")

    _, record = transform_series([path], TransformParams())

    assert record.status == "empty"
    assert (
        record.kept_other_shape,
        record.kept_without_position,
        record.kept_without_orientation,
        record.kept_without_spacing,
    ) == (0, 0, 0, 0)


def test_per_slice_rescale_puts_slices_on_one_scale(tmp_path, make_dicom):
    # 1.1 stores 100 as 2 * 100 - 100 = 100; 1.2 stores 50 meaning 2 * 50 - 100 = 0; 1.3 stores 300.
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0)),
        write_slice(
            make_dicom, tmp_path / "1.2.dcm", uniform(50), (0, 0, 2.0), RescaleSlope=2, RescaleIntercept=-100
        ),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(300), (0, 0, 3.0)),
    ]

    array, record = transform_series(paths, TransformParams())

    assert (record.p_low_value, record.p_high_value) == (0.0, 300.0)
    # 100 / 300 * 255 = 85, 0 -> 0, 300 -> 255.
    assert [int(array[i, 128, 128]) for i in range(3)] == [85, 0, 255]


def test_monochrome1_is_inverted_onto_the_monochrome2_scale(tmp_path, make_dicom):
    # 12 bits stored: MONOCHROME1 100 means 4095 - 100 = 3995 in MONOCHROME2 terms.
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(3995), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(1995), (0, 0, 2.0)),
        write_slice(
            make_dicom,
            tmp_path / "1.3.dcm",
            uniform(100),
            (0, 0, 3.0),
            PhotometricInterpretation="MONOCHROME1",
        ),
    ]

    array, record = transform_series(paths, TransformParams())

    assert (record.p_low_value, record.p_high_value) == (1995.0, 3995.0)
    assert [int(array[i, 128, 128]) for i in range(3)] == [255, 0, 255]


def test_missing_position_falls_back_to_instance_number(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0), instance=3),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(200), (0, 0, 2.0), instance=1),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(300), None, instance=2),
    ]

    _, record = transform_series(paths, TransformParams())

    assert record.order_key == "instance_number"
    assert record.sop_order == ("1.2", "1.3", "1.1")


def test_missing_position_and_instance_number_fall_back_to_sop(tmp_path, make_dicom):
    paths = [
        write_slice(
            make_dicom, tmp_path / f"1.{i}.dcm", uniform(100 * i), None, orientation=None, instance=None
        )
        for i in (3, 1, 2)
    ]

    _, record = transform_series(paths, TransformParams())

    assert record.order_key == "sop"
    assert record.sop_order == ("1.1", "1.2", "1.3")


def test_reading_with_threads_gives_the_same_slices_in_the_same_order(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(300), (0, 0, 3.0)),
        tmp_path / "1.9.dcm",
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(250), (0, 0, 2.0)),
    ]
    paths[1].write_bytes(b"not a DICOM file")

    array, record = transform_series(paths, TransformParams(), threads=3)

    assert record.sop_order == ("1.1", "1.2", "1.3")
    assert reasons(record) == [("1.9", "decode_error")]
    assert [int(array[i, 128, 128]) for i in range(3)] == [0, 191, 255]


def test_an_unreadable_slice_is_excluded_and_no_blank_slice_appears(tmp_path, make_dicom):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0)),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(300), (0, 0, 3.0)),
        tmp_path / "1.2.dcm",
    ]
    paths[2].write_bytes(b"not a DICOM file")

    array, record = transform_series(paths, TransformParams())

    assert array.shape == (2, 256, 256)
    assert (record.n_listed, record.n_decoded, record.n_kept, record.excluded_decode_error) == (3, 2, 2, 1)
    assert reasons(record) == [("1.2", "decode_error")]
    assert record.exclusions[0].message
    assert [int(array[i, 128, 128]) for i in range(2)] == [0, 255]


def test_a_series_with_no_decodable_slice_is_empty(tmp_path):
    paths = [tmp_path / "1.1.dcm", tmp_path / "1.2.dcm"]
    for path in paths:
        path.write_bytes(b"")

    array, record = transform_series(paths, TransformParams())

    assert array is None
    assert (record.status, record.n_listed, record.n_decoded, record.n_kept) == ("empty", 2, 0, 0)
    assert reasons(record) == [("1.1", "decode_error"), ("1.2", "decode_error")]


def test_a_uniform_volume_is_constant(tmp_path, make_dicom):
    paths = [write_slice(make_dicom, tmp_path / f"1.{z}.dcm", uniform(700), (0, 0, z)) for z in range(3)]

    array, record = transform_series(paths, TransformParams())

    assert array is None
    assert (record.status, record.n_kept) == ("constant", 3)
    assert (record.p_low_value, record.p_high_value) == (700.0, 700.0)


def test_signed_pixels_with_fewer_bits_stored_than_allocated_decode_to_their_values(tmp_path, make_dicom):
    # 12-bit two's complement in 16-bit words: 3996 is -100, 100 is +100.
    stored = np.repeat([3996, 100], 32).reshape(8, 8)
    path = write_slice(make_dicom, tmp_path / "1.1.dcm", stored, (0, 0, 0), PixelRepresentation=1)

    array, record = transform_series([path], TransformParams())

    assert (record.p_low_value, record.p_high_value) == (-100.0, 100.0)
    assert (int(array[0, 0, 128]), int(array[0, 255, 128])) == (0, 255)


def test_a_missing_file_raises_rather_than_being_excluded(tmp_path, make_dicom):
    # A dropped share is not a broken Slice: the Series must fail and be retried, not cached short.
    paths = [write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0)), tmp_path / "1.2.dcm"]

    with pytest.raises(OSError):
        transform_series(paths, TransformParams())


@pytest.mark.slow
def test_every_series_of_the_raw_data_sample_transforms():
    sample = sample_dir(load_paths("container").cache)
    if not sample.is_dir():
        pytest.skip(f"no Raw Data sample at {sample}")
    index = read_index(sample)
    slices = index[index["split"].isin(SPLIT_DIRS)]

    statuses, order_keys, excluded = Counter(), Counter(), Counter()
    for (split, study, series), sops in slices.groupby(SERIES_KEY)["SOPInstanceUID"]:
        paths = [slice_path(sample, split, study, series, sop) for sop in sops]
        array, record = transform_series(paths, TransformParams())
        statuses[record.status] += 1
        order_keys[record.order_key] += 1
        excluded.update(e.reason for e in record.exclusions)
        assert array.shape == (record.n_kept, 256, 256)
        assert record.n_kept + len(record.exclusions) == record.n_listed == len(paths)

    # Shown with --log-cli-level=INFO: the sample's odd-case counts.
    logging.getLogger(__name__).info(
        "statuses %s; order keys %s; excluded %s", dict(statuses), dict(order_keys), dict(excluded)
    )
    assert set(statuses) == {"ok"}
    assert set(order_keys) <= {"position", "instance_number", "sop"}
    assert set(excluded) <= set(EXCLUSION_REASONS)


def test_positions_within_float_noise_are_one_position_keeping_the_lower_instance_number(
    tmp_path, make_dicom
):
    paths = [
        write_slice(make_dicom, tmp_path / "1.1.dcm", uniform(100), (0, 0, 1.0), instance=1),
        write_slice(make_dicom, tmp_path / "1.3.dcm", uniform(200), (0, 0, 2.0), instance=3),
        write_slice(make_dicom, tmp_path / "1.2.dcm", uniform(300), (0, 0, 2.0004), instance=2),
    ]

    _, record = transform_series(paths, TransformParams())

    assert record.sop_order == ("1.1", "1.2")
    assert reasons(record) == [("1.3", "duplicate_position")]
