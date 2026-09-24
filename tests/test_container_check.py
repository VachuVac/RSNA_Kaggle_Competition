import pytest

from rsna.container_check import CudaCheck, WriteCheck, measure_cuda, measure_write_access, render_report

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
