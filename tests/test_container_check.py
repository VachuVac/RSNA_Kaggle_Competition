import pytest

from rsna.container_check import (
    CudaCheck,
    ReadSpeed,
    ReadSpeedCheck,
    WriteCheck,
    measure_cuda,
    measure_read_speed,
    measure_write_access,
    render_report,
)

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
