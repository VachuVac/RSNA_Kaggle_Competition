from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless

from rsna.config import load_paths
from rsna.container_check import (
    CudaCheck,
    DecodeCheck,
    DecodedSlice,
    NcclCheck,
    NcclRun,
    ReadSpeed,
    ReadSpeedCheck,
    WriteCheck,
    measure_cuda,
    measure_decode,
    measure_nccl,
    measure_read_speed,
    measure_write_access,
    render_report,
)
from rsna.preprocess.raw_sample import read_index, sample_dir

A5000 = "NVIDIA RTX A5000"


def test_report_renders_cuda_and_write_access_sections():
    cuda = CudaCheck(
        available=True, torch_version="2.10.0+cu128", cuda_version="12.8", devices=(A5000, A5000)
    )
    write = WriteCheck(
        directory="/workspace",
        user="ubuntu",
        uid=1000,
        directory_owner="0:0",
        directory_mode="0777",
        writable=True,
        file_owner="1000:1000",
        file_mode="0644",
        error=None,
    )

    assert render_report([cuda, write]) == (
        "## CUDA\n"
        "\n"
        "| item | value |\n"
        "|---|---|\n"
        "| available | yes |\n"
        "| torch | 2.10.0+cu128 |\n"
        "| CUDA | 12.8 |\n"
        "| device 0 | NVIDIA RTX A5000 |\n"
        "| device 1 | NVIDIA RTX A5000 |\n"
        "\n"
        "## Write access\n"
        "\n"
        "| item | value |\n"
        "|---|---|\n"
        "| user | ubuntu (uid 1000) |\n"
        "| directory | /workspace, owner 0:0, mode 0777 |\n"
        "| create and delete a file | yes |\n"
        "| new file | owner 1000:1000, mode 0644 |\n"
    )


def test_report_flags_cuda_unavailable():
    cuda = CudaCheck(available=False, torch_version="2.10.0+cu128", cuda_version="12.8", devices=())

    assert render_report([cuda]) == (
        "## CUDA\n"
        "\n"
        "| item | value |\n"
        "|---|---|\n"
        "| available | **no** |\n"
        "| torch | 2.10.0+cu128 |\n"
        "| CUDA | 12.8 |\n"
        "| devices | none |\n"
    )


def test_report_shows_why_write_access_failed():
    write = WriteCheck(
        directory="/workspace",
        user="ubuntu",
        uid=1000,
        directory_owner="0:0",
        directory_mode="0755",
        writable=False,
        file_owner=None,
        file_mode=None,
        error="PermissionError: [Errno 13] Permission denied",
    )

    assert render_report([write]) == (
        "## Write access\n"
        "\n"
        "| item | value |\n"
        "|---|---|\n"
        "| user | ubuntu (uid 1000) |\n"
        "| directory | /workspace, owner 0:0, mode 0755 |\n"
        "| create and delete a file | **no**: PermissionError: [Errno 13] Permission denied |\n"
    )


def test_write_access_creates_and_removes_a_probe_file(tmp_path):
    check = measure_write_access(tmp_path)

    assert check.writable
    assert check.error is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.slow
def test_cuda_sees_four_a5000s_on_the_kaggle_torch():
    check = measure_cuda()

    assert check.available
    assert check.torch_version == "2.10.0+cu128"
    assert check.devices == (A5000,) * 4


def test_report_renders_read_speed_with_one_column_per_location():
    check = ReadSpeedCheck(
        small_files=10_000,
        small_file_bytes=65_536,
        sequential_bytes=1_073_741_824,
        evicted=True,
        locations=(
            ReadSpeed(
                location="bind mount /workspace/cache",
                small_files_per_s=(71.4, 1203.6),
                sequential_mb_per_s=(104.2, 2210.0),
            ),
            ReadSpeed(
                location="container /tmp",
                small_files_per_s=(905.0, 22_100.4),
                sequential_mb_per_s=(1648.0, 5000.0),
            ),
        ),
    )

    assert render_report([check]) == (
        "## Read speed\n"
        "\n"
        "| measurement | bind mount /workspace/cache | container /tmp |\n"
        "|---|---|---|\n"
        "| small files, 10 000 × 64 KiB, first read (Linux page cache dropped) | 71 files/s | 905 files/s |\n"
        "| small files, second read | 1 204 files/s | 22 100 files/s |\n"
        "| sequential, one 1 GiB file, first read (Linux page cache dropped) | 104 MB/s | 1 648 MB/s |\n"
        "| sequential, second read | 2 210 MB/s | 5 000 MB/s |\n"
    )


def test_report_says_when_the_first_read_was_of_just_written_files():
    check = ReadSpeedCheck(
        small_files=3,
        small_file_bytes=1000,
        sequential_bytes=1_500_000,
        evicted=False,
        locations=(
            ReadSpeed(location="/tmp", small_files_per_s=(10.0, 20.0), sequential_mb_per_s=(1.0, 2.0)),
        ),
    )

    assert render_report([check]) == (
        "## Read speed\n"
        "\n"
        "| measurement | /tmp |\n"
        "|---|---|\n"
        "| small files, 3 × 1 000 B, first read (just written) | 10 files/s |\n"
        "| small files, second read | 20 files/s |\n"
        "| sequential, one 1 500 000 B file, first read (just written) | 1 MB/s |\n"
        "| sequential, second read | 2 MB/s |\n"
    )


def _two_locations(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    return {"first": first, "second": second}


def _measure_small(locations):
    return measure_read_speed(locations, small_files=5, small_file_bytes=4096, sequential_bytes=3 * 2**20)


def test_read_speed_reports_both_reads_for_every_location_in_order(tmp_path):
    check = _measure_small(_two_locations(tmp_path))

    assert [speed.location for speed in check.locations] == ["first", "second"]
    assert all(rate > 0 for speed in check.locations for rate in speed.small_files_per_s)
    assert all(rate > 0 for speed in check.locations for rate in speed.sequential_mb_per_s)


def test_read_speed_removes_its_scratch_files(tmp_path):
    locations = _two_locations(tmp_path)

    _measure_small(locations)

    assert [list(directory.iterdir()) for directory in locations.values()] == [[], []]


@pytest.mark.slow
def test_read_speed_at_full_size_leaves_no_scratch_files(tmp_path):
    measure_read_speed({"tmp": tmp_path})

    assert list(tmp_path.iterdir()) == []


HUNDRED_MIB = 100 * 2**20
CUMEM_OFF = "NCCL_CUMEM_ENABLE=0"


def _nccl_run(**overrides):
    fields = {
        "workaround": None,
        "completed": True,
        "transports": ("P2P/CUMEM/read",),
        "bus_gb_per_s": 11.84,
        "pinned_memory": True,
        "pinned_error": None,
        "error": None,
    }
    return NcclRun(**(fields | overrides))


def _failed_nccl_run(**overrides):
    return _nccl_run(completed=False, transports=(), bus_gb_per_s=None, **overrides)


def test_report_renders_a_completed_nccl_all_reduce():
    check = NcclCheck(world_size=4, tensor_bytes=HUNDRED_MIB, runs=(_nccl_run(),))

    assert render_report([check]) == (
        "## NCCL\n"
        "\n"
        "| item | value |\n"
        "|---|---|\n"
        "| all-reduce, 4 ranks × 100 MiB | completed |\n"
        "| transport | P2P/CUMEM/read |\n"
        "| bus bandwidth | 11.8 GB/s |\n"
        "| pinned memory on every rank | yes |\n"
        "| workaround needed | none |\n"
    )


def test_report_names_the_workaround_the_completed_retry_needed():
    failed = _failed_nccl_run(error="timed out after 300 s")
    retried = _nccl_run(workaround=CUMEM_OFF, transports=("SHM/direct/direct",), bus_gb_per_s=3.67)
    check = NcclCheck(world_size=4, tensor_bytes=HUNDRED_MIB, runs=(failed, retried))

    assert render_report([check]) == (
        "## NCCL\n"
        "\n"
        "| item | value |\n"
        "|---|---|\n"
        "| all-reduce, 4 ranks × 100 MiB | **no**: timed out after 300 s |\n"
        "| transport | none seen |\n"
        "| bus bandwidth | not measured |\n"
        "| pinned memory on every rank | yes |\n"
        "| all-reduce, 4 ranks × 100 MiB, NCCL_CUMEM_ENABLE=0 | completed |\n"
        "| transport, NCCL_CUMEM_ENABLE=0 | SHM/direct/direct |\n"
        "| bus bandwidth, NCCL_CUMEM_ENABLE=0 | 3.7 GB/s |\n"
        "| pinned memory on every rank, NCCL_CUMEM_ENABLE=0 | yes |\n"
        "| workaround needed | **NCCL_CUMEM_ENABLE=0** |\n"
    )


def test_report_shows_why_nccl_failed_with_every_workaround():
    failed = _failed_nccl_run(
        pinned_memory=False,
        pinned_error="RuntimeError: out of memory",
        error="rank 2 killed by signal 11",
    )
    check = NcclCheck(
        world_size=4,
        tensor_bytes=HUNDRED_MIB,
        runs=(
            failed,
            replace(failed, workaround="NCCL_P2P_DISABLE=1"),
            replace(failed, workaround=CUMEM_OFF),
        ),
    )

    assert render_report([check]).endswith(
        "| all-reduce, 4 ranks × 100 MiB, NCCL_CUMEM_ENABLE=0 | **no**: rank 2 killed by signal 11 |\n"
        "| transport, NCCL_CUMEM_ENABLE=0 | none seen |\n"
        "| bus bandwidth, NCCL_CUMEM_ENABLE=0 | not measured |\n"
        "| pinned memory on every rank, NCCL_CUMEM_ENABLE=0 | **no**: RuntimeError: out of memory |\n"
        "| workaround needed | unknown: every run failed |\n"
    )


def test_report_says_when_a_rank_died_before_trying_pinned_memory():
    check = NcclCheck(
        world_size=4, tensor_bytes=HUNDRED_MIB, runs=(_failed_nccl_run(pinned_memory=None, error="x"),)
    )

    assert "| pinned memory on every rank | not reached |\n" in render_report([check])


def test_report_escapes_a_pipe_inside_an_error_so_the_table_keeps_its_columns():
    check = NcclCheck(
        world_size=4, tensor_bytes=HUNDRED_MIB, runs=(_failed_nccl_run(error="rank 0 exited 1: a | b"),)
    )

    assert "| all-reduce, 4 ranks × 100 MiB | **no**: rank 0 exited 1: a \\| b |\n" in render_report([check])


@pytest.mark.slow
def test_nccl_all_reduce_completes_across_four_gpus():
    check = measure_nccl(world_size=4)

    final = check.runs[-1]
    assert final.completed, final.error
    assert final.transports
    assert final.bus_gb_per_s > 0
    assert final.pinned_memory


EXPLICIT, IMPLICIT = "1.2.840.10008.1.2.1", "1.2.840.10008.1.2"
JPEG_LOSSLESS, JPEG_2000 = "1.2.840.10008.1.2.4.70", "1.2.840.10008.1.2.4.90"


def test_report_renders_one_decoded_slice_per_transfer_syntax_and_names_the_missing_ones():
    check = DecodeCheck(
        slices=(
            DecodedSlice(EXPLICIT, "train_series/1/2/3.dcm", (512, 512), "uint16", "0123456789abcdef", None),
            DecodedSlice(JPEG_2000, "test_series/4/5/6.dcm", None, None, None, "RuntimeError: no plugin"),
        ),
        missing=(IMPLICIT, JPEG_LOSSLESS),
    )

    assert not check.ok
    assert render_report([check]) == (
        "## DICOM decode\n"
        "\n"
        "| transfer syntax | Slice | shape | dtype | checksum |\n"
        "|---|---|---|---|---|\n"
        "| Explicit VR LE | train_series/1/2/3.dcm | 512 × 512 | uint16 | 0123456789abcdef |\n"
        "| JPEG 2000 | test_series/4/5/6.dcm | **no**: RuntimeError: no plugin |  |  |\n"
        "| Implicit VR LE | none in the sample |  |  |  |\n"
        "| JPEG Lossless | none in the sample |  |  |  |\n"
    )


def test_decode_check_passes_when_every_transfer_syntax_decodes():
    check = DecodeCheck(
        slices=tuple(
            DecodedSlice(uid, f"{uid}.dcm", (2, 2), "uint16", "0" * 16, None)
            for uid in (EXPLICIT, IMPLICIT, JPEG_LOSSLESS, JPEG_2000)
        ),
        missing=(),
    )
    assert check.ok


def sample_index(rows):
    return pd.DataFrame(rows, columns=["relpath", "transfer_syntax"])


def test_decode_takes_the_first_slice_of_each_transfer_syntax(tmp_path, make_dicom):
    pixels = np.full((64, 64), 7, dtype=np.uint16)
    for name, syntax in [
        ("a", ExplicitVRLittleEndian),
        ("b", ExplicitVRLittleEndian),
        ("c", JPEG2000Lossless),
    ]:
        make_dicom(tmp_path / f"{name}.dcm", pixels, syntax)
    index = sample_index([("b.dcm", EXPLICIT), ("c.dcm", JPEG_2000), ("a.dcm", EXPLICIT)])

    check = measure_decode(tmp_path, index)

    assert [(s.transfer_syntax, s.relpath) for s in check.slices] == [
        (EXPLICIT, "a.dcm"),
        (JPEG_2000, "c.dcm"),
    ]
    assert check.missing == (IMPLICIT, JPEG_LOSSLESS)


def test_decode_reports_shape_dtype_and_checksum_of_the_stored_values(tmp_path, make_dicom):
    make_dicom(tmp_path / "a.dcm", np.zeros((64, 32), dtype=np.uint16), ImplicitVRLittleEndian)

    (decoded,) = measure_decode(tmp_path, sample_index([("a.dcm", IMPLICIT)])).slices

    assert (decoded.shape, decoded.dtype, decoded.error) == ((64, 32), "uint16", None)
    # sha256 of 64 * 32 * 2 zero bytes
    assert decoded.checksum == "ad7facb2586fc6e9"


def test_decode_reports_an_unreadable_slice_instead_of_raising(tmp_path):
    (tmp_path / "a.dcm").write_bytes(b"not a DICOM file")

    (decoded,) = measure_decode(tmp_path, sample_index([("a.dcm", EXPLICIT)])).slices

    assert (decoded.checksum, decoded.error is None) == (None, False)


@pytest.mark.slow
def test_raw_data_sample_decodes_in_every_transfer_syntax():
    sample = sample_dir(load_paths().cache)

    check = measure_decode(sample, read_index(sample))

    assert check.ok, render_report([check])
