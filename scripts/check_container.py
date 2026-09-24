"""Check the Training Container and print the report as Markdown.

Run inside the container (env/docker/README.md has the start command):

    python scripts/check_container.py [--out path.md]

Sections: CUDA (availability, devices, torch and CUDA versions), write access (can the
current user create and delete a file in the profile's repo directory, with what owner and
mode), read speed (small-file and sequential reads, two passes, in the profile's Cache
directory against the container's own /tmp) and NCCL (an all-reduce of 100 MiB across all
visible GPUs: completion, transport, bus bandwidth, pinned memory on every rank; while it fails
or hangs, retries with NCCL_P2P_DISABLE=1, then NCCL_CUMEM_ENABLE=0, and the variable the
completed run needed is stated in the report and on stderr).
Creates and removes one probe file in the repo root and a scratch directory of ~1.7 GB in each
read-speed location; the read-speed section takes a few minutes. NCCL runs only with two or more
GPUs. Exits 1 when CUDA is unavailable, the repo is not writable or no NCCL run completed, so a
failed check is visible in a shell.
"""

import argparse
import sys
import tempfile
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.container_check import (
    measure_cuda,
    measure_nccl,
    measure_read_speed,
    measure_write_access,
    render_report,
)


def main(argv: list[str] | None = None) -> int:
    """Measure, render, print or write. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None, help="write the Markdown here instead of stdout")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    cuda = measure_cuda()
    write = measure_write_access(paths.repo)
    paths.cache.mkdir(parents=True, exist_ok=True)
    # The baseline is the container's own filesystem, which no config path names: use its temp dir.
    read_speed = measure_read_speed(
        {
            f"bind mount {paths.cache.as_posix()}": paths.cache,
            f"container {tempfile.gettempdir()}": Path(tempfile.gettempdir()),
        }
    )
    checks = [cuda, write, read_speed]
    nccl = measure_nccl(world_size=len(cuda.devices)) if len(cuda.devices) >= 2 else None
    if nccl is not None:
        checks.append(nccl)
        if nccl.workaround:
            print(
                f"NCCL completed only with {nccl.workaround}; multi-GPU runs need it (NCCL section).",
                file=sys.stderr,
            )
    markdown = render_report(checks)
    if args.out is None:
        print(markdown, end="")
    else:
        args.out.write_text(markdown, encoding="utf8")
        print(f"wrote {args.out}")
    nccl_ok = nccl is None or nccl.completed
    return 0 if cuda.available and write.writable and nccl_ok else 1


if __name__ == "__main__":
    sys.exit(main())
