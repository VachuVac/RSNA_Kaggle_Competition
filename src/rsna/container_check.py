"""Training Container check: measures what milestone 2 must prove and renders it as Markdown.

Each check is a frozen dataclass produced by a `measure_*` function and rendered by
`render_report`, so the rendering is testable with hand-written values while measuring needs the
container (CUDA, the `/workspace` bind mount and its read speed against the container's own
filesystem). `scripts/check_container.py` runs the measurements inside the container and prints
the report, which milestone 2's experiment note records.
torch is imported inside `measure_cuda` only, so the renderer imports anywhere.
"""

import getpass
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

_SEQUENTIAL_CHUNK = 8 * 2**20  # bytes per read or write call on the sequential file
# Drops only this kernel's page cache: on the bind mount the Windows host may still cache the files.
_CAN_EVICT = hasattr(os, "posix_fadvise")


@dataclass(frozen=True)
class CudaCheck:
    """Whether torch sees CUDA on this driver, and which torch build and devices it sees."""

    available: bool
    torch_version: str
    cuda_version: str | None  # CUDA version torch was built with
    devices: tuple[str, ...]  # device names, index order

    title = "CUDA"
    columns = ("item", "value")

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
    columns = ("item", "value")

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


@dataclass(frozen=True)
class ReadSpeed:
    """Read rates measured in one directory; each pair is (first read, second read)."""

    location: str  # column header in the report
    small_files_per_s: tuple[float, float]  # open + read + close of a whole small file
    sequential_mb_per_s: tuple[float, float]  # MB = 10**6 bytes


@dataclass(frozen=True)
class ReadSpeedCheck:
    """Small-file and sequential read rates per location, with the sizes they were measured at.

    Decides the Cache file layout for the Preprocessing Pass: one file per Series, or shards.
    """

    small_files: int
    small_file_bytes: int  # 65 536 = one 256x256 uint8 Slice
    sequential_bytes: int
    evicted: bool  # the written files were dropped from the Linux page cache before the first read
    locations: tuple[ReadSpeed, ...]

    title = "Read speed"

    @property
    def columns(self) -> tuple[str, ...]:
        """Table header: the measurement, then one column per location."""
        return ("measurement", *(speed.location for speed in self.locations))

    def rows(self) -> list[tuple[str, ...]]:
        """Table rows `(measurement, value per location...)` for the report."""
        first = "first read (Linux page cache dropped)" if self.evicted else "first read (just written)"
        small = f"small files, {_count(self.small_files)} × {_size(self.small_file_bytes)}"
        sequential = f"sequential, one {_size(self.sequential_bytes)} file"
        files = [[f"{_count(s.small_files_per_s[i])} files/s" for s in self.locations] for i in (0, 1)]
        mbs = [[f"{_count(s.sequential_mb_per_s[i])} MB/s" for s in self.locations] for i in (0, 1)]
        return [
            (f"{small}, {first}", *files[0]),
            ("small files, second read", *files[1]),
            (f"{sequential}, {first}", *mbs[0]),
            ("sequential, second read", *mbs[1]),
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


def measure_read_speed(
    locations: dict[str, Path],
    small_files: int = 10_000,
    small_file_bytes: int = 65_536,
    sequential_bytes: int = 2**30,
) -> ReadSpeedCheck:
    """Write test files into each directory, time two read passes over them, delete them.

    `locations` maps a column header to an existing directory. In each, a scratch directory
    `.read-speed-*` receives `small_files` files of `small_file_bytes` and one file of
    `sequential_bytes`. The files are fsync'ed and, where the OS has `posix_fadvise`, dropped from
    the page cache, so the first read goes through the filesystem (the Windows host may still cache
    bind-mount files) and the second shows what the
    page cache adds across epochs. The scratch directory is removed even when measuring fails.
    Needs `small_files * small_file_bytes + sequential_bytes` free in each location and takes
    minutes at the defaults on the bind mount. Raises `OSError` when a directory is missing or full.
    """
    speeds = []
    for location, directory in locations.items():
        scratch = Path(tempfile.mkdtemp(prefix=".read-speed-", dir=directory))
        try:
            speeds.append(
                _measure_location(location, scratch, small_files, small_file_bytes, sequential_bytes)
            )
        finally:
            shutil.rmtree(scratch)
    return ReadSpeedCheck(
        small_files=small_files,
        small_file_bytes=small_file_bytes,
        sequential_bytes=sequential_bytes,
        evicted=_CAN_EVICT,
        locations=tuple(speeds),
    )


def render_report(checks: list[CudaCheck | WriteCheck | ReadSpeedCheck]) -> str:
    """One `## <title>` section per check, each a Markdown table, in the given order."""
    sections = []
    for check in checks:
        header = f"| {' | '.join(check.columns)} |\n|{'---|' * len(check.columns)}"
        table = "\n".join(f"| {' | '.join(row)} |" for row in check.rows())
        sections.append(f"## {check.title}\n\n{header}\n{table}\n")
    return "\n".join(sections)


def _measure_location(
    location: str, scratch: Path, small_files: int, small_file_bytes: int, sequential_bytes: int
) -> ReadSpeed:
    small = [scratch / f"{i:05d}.bin" for i in range(small_files)]
    payload = os.urandom(small_file_bytes)
    for path in small:
        _write(path, [payload])
    sequential = scratch / "sequential.bin"
    chunk = os.urandom(_SEQUENTIAL_CHUNK)
    full, rest = divmod(sequential_bytes, _SEQUENTIAL_CHUNK)
    _write(sequential, [chunk] * full + [chunk[:rest]])

    first, second = [(_read_small(small), _read_sequential(sequential, sequential_bytes)) for _ in range(2)]
    return ReadSpeed(
        location=location,
        small_files_per_s=(first[0], second[0]),
        sequential_mb_per_s=(first[1], second[1]),
    )


def _write(path: Path, chunks: list[bytes]) -> None:
    with path.open("xb") as f:
        for chunk in chunks:
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
        if _CAN_EVICT:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _read_small(paths: list[Path]) -> float:
    """Files per second."""
    start = time.perf_counter()
    for path in paths:
        with path.open("rb") as f:
            f.read()
    return len(paths) / (time.perf_counter() - start)


def _read_sequential(path: Path, size: int) -> float:
    """MB per second (10**6 bytes)."""
    buffer = memoryview(bytearray(_SEQUENTIAL_CHUNK))
    start = time.perf_counter()
    with path.open("rb", buffering=0) as f:
        while f.readinto(buffer):
            pass
    return size / 1e6 / (time.perf_counter() - start)


def _owner_mode(path: Path) -> tuple[str, str]:
    st = path.stat()
    return f"{st.st_uid}:{st.st_gid}", f"{stat.S_IMODE(st.st_mode):04o}"


def _count(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def _size(n_bytes: int) -> str:
    for unit, factor in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if n_bytes >= factor and n_bytes % factor == 0:
            return f"{_count(n_bytes // factor)} {unit}"
    return f"{_count(n_bytes)} B"


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "**no**"
