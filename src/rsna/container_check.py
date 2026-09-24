"""Training Container check: measures what milestone 2 must prove and renders it as Markdown.

Each check is a frozen dataclass produced by a `measure_*` function and rendered by
`render_report`, so the rendering is testable with hand-written values while measuring needs the
container (CUDA, the `/workspace` bind mount). `scripts/check_container.py` runs the measurements
inside the container and prints the report, which milestone 2's experiment note records.
torch is imported inside `measure_cuda` only, so the renderer imports anywhere.
"""

import getpass
import os
import stat
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CudaCheck:
    """Whether torch sees CUDA on this driver, and which torch build and devices it sees."""

    available: bool
    torch_version: str
    cuda_version: str | None  # CUDA version torch was built with
    devices: tuple[str, ...]  # device names, index order

    title = "CUDA"

    def rows(self) -> list[tuple[str, str]]:
        """Table rows `(item, value)` for the report."""
        devices = [(f"device {i}", name) for i, name in enumerate(self.devices)] or [("devices", "none")]
        return [
            ("available", _yes_no(self.available)),
            ("torch", self.torch_version),
            ("CUDA", self.cuda_version or "none"),
            *devices,
        ]


@dataclass(frozen=True)
class WriteCheck:
    """Whether the current user can create and delete a file in a directory, and the ownership seen.

    Decides between bypass mode as `ubuntu` and the root + auto-mode fallback (ADR-0007).
    """

    directory: str
    user: str
    uid: int | None  # None where the OS has no uid (Windows)
    directory_owner: str  # "uid:gid"
    directory_mode: str  # octal permission bits, e.g. "0777"
    writable: bool
    file_owner: str | None  # of the probe file; None when it could not be created
    file_mode: str | None
    error: str | None  # "ExceptionType: message" when not writable

    title = "Write access"

    def rows(self) -> list[tuple[str, str]]:
        """Table rows `(item, value)` for the report."""
        user = self.user if self.uid is None else f"{self.user} (uid {self.uid})"
        rows = [
            ("user", user),
            ("directory", f"{self.directory}, owner {self.directory_owner}, mode {self.directory_mode}"),
        ]
        if not self.writable:
            return [*rows, ("create and delete a file", f"{_yes_no(False)}: {self.error}")]
        return [
            *rows,
            ("create and delete a file", _yes_no(True)),
            ("new file", f"owner {self.file_owner}, mode {self.file_mode}"),
        ]


def measure_cuda() -> CudaCheck:
    """Query torch for CUDA availability, its build versions and the visible device names."""
    import torch

    available = torch.cuda.is_available()
    count = torch.cuda.device_count() if available else 0
    devices = tuple(torch.cuda.get_device_name(i) for i in range(count))
    return CudaCheck(
        available=available,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        devices=devices,
    )


def measure_write_access(directory: Path) -> WriteCheck:
    """Create, stat and delete a probe file in `directory` as the current user.

    Side effect: a file named `.write-probe-<pid>` exists in `directory` for the duration of the
    call; if it cannot be deleted it stays behind and the check reports not writable. A failure to
    create, stat or delete the probe is reported in the result, not raised. Raises `OSError` only
    when `directory` itself cannot be stat'ed (for example, it does not exist).
    """
    probe = directory / f".write-probe-{os.getpid()}"
    file_owner = file_mode = error = None
    try:
        with probe.open("xb") as f:
            f.write(b"probe")
        file_owner, file_mode = _owner_mode(probe)
        probe.unlink()
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
    directory_owner, directory_mode = _owner_mode(directory)
    return WriteCheck(
        directory=directory.as_posix(),
        user=getpass.getuser(),
        uid=os.getuid() if hasattr(os, "getuid") else None,
        directory_owner=directory_owner,
        directory_mode=directory_mode,
        writable=error is None,
        file_owner=file_owner,
        file_mode=file_mode,
        error=error,
    )


def render_report(checks: list[CudaCheck | WriteCheck]) -> str:
    """One `## <title>` section per check, each a two-column Markdown table, in the given order."""
    sections = []
    for check in checks:
        table = "\n".join(f"| {item} | {value} |" for item, value in check.rows())
        sections.append(f"## {check.title}\n\n| item | value |\n|---|---|\n{table}\n")
    return "\n".join(sections)


def _owner_mode(path: Path) -> tuple[str, str]:
    st = path.stat()
    return f"{st.st_uid}:{st.st_gid}", f"{stat.S_IMODE(st.st_mode):04o}"


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "**no**"
