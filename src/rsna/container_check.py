"""Training Container check: measures what milestone 2 must prove and renders it as Markdown.

Each check is a frozen dataclass produced by a `measure_*` function and rendered by
`render_report`, so the rendering is testable with hand-written values while measuring needs the
container (CUDA, the `/workspace` bind mount and its read speed against the container's own
filesystem, an NCCL all-reduce across the GPUs, DICOM decoding of the Raw Data sample).
`scripts/check_container.py` runs the measurements inside the container and prints the report,
which milestone 2's experiment note records; its decode section alone also runs in the Prep Env,
so the two environments' checksums can be compared.
torch is imported only inside `measure_cuda` and the NCCL rank processes, so the renderer imports
anywhere.
"""

import getpass
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pydicom.errors import InvalidDicomError

from rsna.data.raw import TRANSFER_SYNTAXES, decode_slice

_SEQUENTIAL_CHUNK = 8 * 2**20  # bytes per read or write call on the sequential file
# Drops only this kernel's page cache: on the bind mount the Windows host may still cache the files.
_CAN_EVICT = hasattr(os, "posix_fadvise")
# Tried in order while runs fail. Under WSL2 NCCL's cuMem allocator fails at init with CUDA error
# 999 whether or not P2P is disabled (docs/environment.md), so P2P alone is not enough.
NCCL_WORKAROUNDS = ("NCCL_P2P_DISABLE=1", "NCCL_CUMEM_ENABLE=0")
_NCCL_TRANSPORT = re.compile(r" via (\S+)")  # "Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read"
_NCCL_WARN = re.compile(r"(\S+) NCCL WARN (.*)")  # "... include/alloc.h:237 NCCL WARN Cuda failure 999"
_EXCEPTION_LINE = re.compile(r"[\w.]*(Error|Exception)\b")  # "torch.distributed.DistBackendError: ..."
_NCCL_WARMUP = 5
# pydicom signals a bad file or a missing plugin with any of these, depending on where it fails.
_DECODE_ERRORS = (
    InvalidDicomError, AttributeError, KeyError, NotImplementedError,
    OSError, RuntimeError, TypeError, ValueError,
)  # fmt: skip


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


@dataclass(frozen=True)
class NcclRun:
    """One all-reduce attempt across all ranks, each rank a process on its own GPU."""

    workaround: str | None  # "NAME=value" set for this run, one of NCCL_WORKAROUNDS; None: plain run
    completed: bool  # every rank exited cleanly with the correct sum
    transports: tuple[str, ...]  # distinct NCCL connections from NCCL_DEBUG=INFO, e.g. "SHM/direct/direct"
    bus_gb_per_s: float | None  # all-reduce bus bandwidth, GB = 10**9 bytes; None when not completed
    pinned_memory: bool | None  # every rank allocated and copied a pinned buffer; None: a rank never tried
    pinned_error: str | None  # "ExceptionType: message" of the first rank whose pinned buffer failed
    error: str | None  # why the run did not complete


@dataclass(frozen=True)
class NcclCheck:
    """NCCL all-reduce across the GPUs: a plain run, then one per workaround until a run completes.

    Decides whether four-GPU training works under WSL2 as built, or which NCCL variable it needs.
    """

    world_size: int
    tensor_bytes: int
    runs: tuple[NcclRun, ...]

    title = "NCCL"
    columns = ("item", "value")

    @property
    def completed(self) -> bool:
        """Some run completed, with or without a workaround."""
        return any(run.completed for run in self.runs)

    @property
    def workaround(self) -> str | None:
        """The "NAME=value" the completed run needed; None if the plain run or no run completed."""
        return next((run.workaround for run in self.runs if run.completed), None)

    def rows(self) -> list[tuple[str, str]]:
        """Table rows `(item, value)` for the report; a retry's rows name its variable."""
        rows = []
        for run in self.runs:
            suffix = f", {run.workaround}" if run.workaround else ""
            outcome = "completed" if run.completed else f"{_yes_no(False)}: {run.error}"
            bandwidth = "not measured" if run.bus_gb_per_s is None else f"{run.bus_gb_per_s:.1f} GB/s"
            if run.pinned_memory is None:
                pinned = "not reached"
            else:
                pinned = _yes_no(True) if run.pinned_memory else f"{_yes_no(False)}: {run.pinned_error}"
            rows += [
                (f"all-reduce, {self.world_size} ranks × {_size(self.tensor_bytes)}{suffix}", outcome),
                (f"transport{suffix}", ", ".join(run.transports) or "none seen"),
                (f"bus bandwidth{suffix}", bandwidth),
                (f"pinned memory on every rank{suffix}", pinned),
            ]
        if not self.completed:
            needed = "unknown: every run failed"
        else:
            needed = f"**{self.workaround}**" if self.workaround else "none"
        return [*rows, ("workaround needed", needed)]


@dataclass(frozen=True)
class DecodedSlice:
    """One Slice decoded with `rsna.data.raw.decode_slice`; the array fields are None on failure."""

    transfer_syntax: str  # UID
    relpath: str  # relative to the sample root, Raw Data layout
    shape: tuple[int, ...] | None
    dtype: str | None
    checksum: str | None  # first 16 hex digits of the sha256 of the array's C-order bytes
    error: str | None  # "ExceptionType: message" when decoding failed


@dataclass(frozen=True)
class DecodeCheck:
    """One decoded Slice per transfer syntax in the Raw Data sample, and the expected ones it lacks.

    Proves the decoder stack; equal checksums in two environments prove they see the same pixels.
    """

    slices: tuple[DecodedSlice, ...]
    missing: tuple[str, ...]  # UIDs of TRANSFER_SYNTAXES with no Slice in the sample

    title = "DICOM decode"
    columns = ("transfer syntax", "Slice", "shape", "dtype", "checksum")

    @property
    def ok(self) -> bool:
        """Every expected transfer syntax is present and every Slice decoded."""
        return not self.missing and all(s.error is None for s in self.slices)

    def rows(self) -> list[tuple[str, ...]]:
        """Table rows, one per decoded Slice, then one per missing transfer syntax."""
        rows = []
        for s in self.slices:
            name = TRANSFER_SYNTAXES.get(s.transfer_syntax, s.transfer_syntax)
            if s.error is not None:
                rows.append((name, s.relpath, f"{_yes_no(False)}: {s.error}", "", ""))
            else:
                shape = " × ".join(map(str, s.shape or ()))
                rows.append((name, s.relpath, shape, s.dtype or "", s.checksum or ""))
        return rows + [(TRANSFER_SYNTAXES[uid], "none in the sample", "", "", "") for uid in self.missing]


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


def measure_nccl(
    world_size: int = 4,
    tensor_bytes: int = 100 * 2**20,
    iterations: int = 20,
    timeout_s: float = 300.0,
) -> NcclCheck:
    """All-reduce float32 `tensor_bytes` over `world_size` GPUs with NCCL, one process per GPU.

    Each rank first allocates a pinned host buffer of `tensor_bytes` and copies it to its GPU, then
    checks one all-reduce for the right sum and times `iterations` more. The ranks are child
    processes on 127.0.0.1 with `NCCL_DEBUG=INFO`, killed after `timeout_s`, so a hang is reported,
    not waited on. The first run has every NCCL_WORKAROUNDS variable unset; while runs fail, the
    next is retried with one workaround set, in order, and none is ever set outside these runs.
    Needs `world_size` visible GPUs and the `rsna` package importable by a child interpreter.
    Failures are reported in the result, not raised. ~15 s per run, up to `timeout_s` on a hang.
    """
    runs = []
    for workaround in (None, *NCCL_WORKAROUNDS):
        runs.append(_run_nccl(world_size, tensor_bytes, iterations, timeout_s, workaround))
        if runs[-1].completed:
            break
    return NcclCheck(world_size=world_size, tensor_bytes=tensor_bytes, runs=tuple(runs))


def measure_decode(root: Path, index: pd.DataFrame) -> DecodeCheck:
    """Decode the first Slice (by `relpath`) of every transfer syntax listed in `index`.

    `index` has the columns `relpath` (POSIX, relative to `root`) and `transfer_syntax` (UID), as
    in the Raw Data sample's index. The expected TRANSFER_SYNTAXES come first in their order, then
    any other syntax found. A Slice that fails to decode is reported in the result, not raised.
    Reads one file per transfer syntax.
    """
    firsts = index.sort_values("relpath").drop_duplicates("transfer_syntax")
    by_syntax = dict(zip(firsts["transfer_syntax"], firsts["relpath"], strict=True))
    order = [uid for uid in TRANSFER_SYNTAXES if uid in by_syntax]
    order += sorted(set(by_syntax) - set(TRANSFER_SYNTAXES))
    slices = tuple(_decode_one(root, uid, by_syntax[uid]) for uid in order)
    missing = tuple(uid for uid in TRANSFER_SYNTAXES if uid not in by_syntax)
    return DecodeCheck(slices=slices, missing=missing)


def render_report(checks: list[CudaCheck | WriteCheck | ReadSpeedCheck | NcclCheck | DecodeCheck]) -> str:
    """One `## <title>` section per check, each a Markdown table, in the given order.

    A "|" inside a cell (error messages carry them) is escaped so it cannot split the cell.
    """
    sections = []
    for check in checks:
        header = f"| {' | '.join(check.columns)} |\n|{'---|' * len(check.columns)}"
        table = "\n".join(f"| {' | '.join(map(_escape_cell, row))} |" for row in check.rows())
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


def _run_nccl(
    world_size: int, tensor_bytes: int, iterations: int, timeout_s: float, workaround: str | None
) -> NcclRun:
    """Spawn one `_nccl_rank` process per GPU with `workaround` set; summarise logs and reports."""
    names = {item.split("=")[0] for item in NCCL_WORKAROUNDS}
    env = {k: v for k, v in os.environ.items() if k not in names}
    env |= {
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(_free_port()),
        "WORLD_SIZE": str(world_size),
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "INIT,P2P,SHM,NET",
    }
    if workaround:
        name, value = workaround.split("=")
        env[name] = value
    code = f"from rsna.container_check import _nccl_rank; _nccl_rank({tensor_bytes}, {iterations})"
    with tempfile.TemporaryDirectory(prefix="nccl-check-") as scratch:
        # Files, not pipes: four ranks writing NCCL INFO into unread pipes would block.
        logs = [Path(scratch, f"rank{rank}.log") for rank in range(world_size)]
        reports = [Path(scratch, f"rank{rank}.json") for rank in range(world_size)]
        processes = []
        for rank in range(world_size):
            with logs[rank].open("wb") as log:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, "-c", code, str(reports[rank])],
                        env=env | {"RANK": str(rank), "LOCAL_RANK": str(rank)},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        killed = _wait_all(processes, time.monotonic() + timeout_s)
        texts = [log.read_text(errors="replace") for log in logs]
        results = [_read_report(path) for path in reports]

    # A rank that died on its own is usually why the others hung, so its cause comes first.
    cause = _first_rank_failure(processes, texts, killed)
    error = f"timed out after {timeout_s:.0f} s" if any(killed) else None
    error = "; ".join(filter(None, [error, cause])) or None
    seconds = [r["seconds"] for r in results if "seconds" in r]
    if error is None and len(seconds) < world_size:
        error = "a rank exited without reporting its timing"
    pinned_errors = [r["pinned_error"] for r in results if r.get("pinned_error")]
    pinned_tried = all("pinned_error" in r for r in results)
    # Bus bandwidth as nccl-tests defines it for all-reduce; the slowest rank sets the time.
    bus = None if error else tensor_bytes / max(seconds) * 2 * (world_size - 1) / world_size / 1e9
    return NcclRun(
        workaround=workaround,
        completed=error is None,
        transports=tuple(sorted({m for text in texts for m in _NCCL_TRANSPORT.findall(text)})),
        bus_gb_per_s=bus,
        pinned_memory=False if pinned_errors else (True if pinned_tried else None),
        pinned_error=pinned_errors[0] if pinned_errors else None,
        error=error,
    )


def _nccl_rank(tensor_bytes: int, iterations: int) -> None:
    """Body of one NCCL rank process; `RANK` and `WORLD_SIZE` come from the environment.

    Entry point of the child interpreter: `_run_nccl` imports it by name in a `-c` string, so a
    rename must change both.

    Writes a JSON report to `sys.argv[1]` after the pinned-memory probe and again with the seconds
    per all-reduce, so a later hang still leaves the pinned-memory result.
    """
    import torch
    import torch.distributed as dist

    report_path = Path(sys.argv[1])
    rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    report: dict[str, object] = {"pinned_error": None}
    try:
        host = torch.empty(tensor_bytes, dtype=torch.uint8, pin_memory=True)
        host.to(device, non_blocking=True)
        torch.cuda.synchronize(device)
    except RuntimeError as exc:
        report["pinned_error"] = f"{type(exc).__name__}: {exc}".splitlines()[0]
    report_path.write_text(json.dumps(report))

    dist.init_process_group("nccl", device_id=device)
    tensor = torch.full((tensor_bytes // 4,), float(rank + 1), device=device)  # float32
    dist.all_reduce(tensor)
    expected = world_size * (world_size + 1) / 2
    if not bool((tensor == expected).all()):
        raise RuntimeError(f"all-reduce sum is wrong: expected {expected}, got {tensor[0].item()}")
    for _ in range(_NCCL_WARMUP):
        dist.all_reduce(tensor)
    torch.cuda.synchronize(device)
    dist.barrier()
    start = time.perf_counter()
    for _ in range(iterations):
        dist.all_reduce(tensor)
    torch.cuda.synchronize(device)
    report["seconds"] = (time.perf_counter() - start) / iterations
    dist.destroy_process_group()
    report_path.write_text(json.dumps(report))


def _read_report(path: Path) -> dict:
    """A rank's JSON report; empty when it never wrote one or was killed mid-write."""
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _wait_all(processes: list[subprocess.Popen], deadline: float) -> list[bool]:
    """Per process, whether it was still running at `deadline` (monotonic) and so was killed."""
    try:
        for process in processes:
            process.wait(timeout=max(deadline - time.monotonic(), 0))
    except subprocess.TimeoutExpired:
        killed = [process.poll() is None for process in processes]
        for process in processes:
            process.kill()
            process.wait()
        return killed
    return [False] * len(processes)


def _first_rank_failure(
    processes: list[subprocess.Popen], texts: list[str], killed: list[bool]
) -> str | None:
    """Why the lowest-numbered rank that exited on its own failed; None when none failed."""
    for rank, (process, text, was_killed) in enumerate(zip(processes, texts, killed, strict=True)):
        if was_killed:
            continue
        if process.returncode < 0:
            return f"rank {rank} killed by signal {-process.returncode}"
        if process.returncode > 0:
            # NCCL's first WARN names the root cause; torch's exception only says "unhandled cuda
            # error" and is followed by a teardown warning.
            if warn := _NCCL_WARN.search(text):
                cause = f"NCCL WARN {warn[2].strip()} ({warn[1]})"
            else:
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                cause = next(
                    (line for line in reversed(lines) if _EXCEPTION_LINE.match(line)), "no exception"
                )
            return f"rank {rank} exited {process.returncode}: {cause[:200]}"
    return None


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _decode_one(root: Path, transfer_syntax: str, relpath: str) -> DecodedSlice:
    try:
        pixels = decode_slice(root / relpath)
    except _DECODE_ERRORS as exc:
        return DecodedSlice(transfer_syntax, relpath, None, None, None, f"{type(exc).__name__}: {exc}")
    checksum = hashlib.sha256(pixels.tobytes(order="C")).hexdigest()[:16]
    return DecodedSlice(transfer_syntax, relpath, pixels.shape, str(pixels.dtype), checksum, None)


def _escape_cell(text: str) -> str:
    return text.replace("|", r"\|")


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
