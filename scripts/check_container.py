"""Check the Training Container and print the report as Markdown.

Run inside the container (env/docker/README.md has the start command):

    python scripts/check_container.py [--out path.md] [--sections decode,...]

Sections: CUDA (availability, devices, torch and CUDA versions), write access (can the
current user create and delete a file in the profile's repo directory, with what owner and
mode), read speed (small-file and sequential reads, two passes, in the profile's Cache
directory against the container's own /tmp) and NCCL (an all-reduce of 100 MiB across all
visible GPUs: completion, transport, bus bandwidth, pinned memory on every rank; while it fails
or hangs, retries with NCCL_P2P_DISABLE=1, then NCCL_CUMEM_ENABLE=0, and the variable the
completed run needed is stated in the report and on stderr) and DICOM decode (one Slice per
transfer syntax from the Raw Data sample in `<cache>/raw-sample/`: shape, dtype and a checksum of
the decoded array).
`--sections decode` runs the decode section alone; it needs no torch, so it also runs in the Prep
Env, whose checksums must equal the container's (recorded in experiment note 001).
Creates and removes one probe file in the repo root and a scratch directory of ~1.7 GB in each
read-speed location; the read-speed section takes a few minutes. NCCL runs only with two or more
GPUs. Exits 1 when CUDA is unavailable, the repo is not writable, no NCCL run completed, or a
transfer syntax is missing from the sample or fails to decode, so a failed check is visible in a
shell.
"""

import argparse
import sys
import tempfile
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.container_check import (
    measure_cuda,
    measure_decode,
    measure_nccl,
    measure_read_speed,
    measure_write_access,
    render_report,
)
from rsna.preprocess.raw_sample import read_index, sample_dir

SECTIONS = ("cuda", "write", "read-speed", "nccl", "decode")


def main(argv: list[str] | None = None) -> int:
    """Measure, render, print or write. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None, help="write the Markdown here instead of stdout")
    parser.add_argument(
        "--sections",
        type=lambda text: text.split(","),
        default=list(SECTIONS),
        help=f"comma-separated subset of {','.join(SECTIONS)} (default: all)",
    )
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        parser.error(f"unknown sections {sorted(unknown)}; choose from {','.join(SECTIONS)}")
    wanted = set(args.sections)

    paths = load_paths(args.profile, args.paths)
    checks, ok = [], True
    cuda = measure_cuda() if wanted & {"cuda", "nccl"} else None
    if "cuda" in wanted:
        checks.append(cuda)
        ok &= cuda.available
    if "write" in wanted:
        write = measure_write_access(paths.repo)
        checks.append(write)
        ok &= write.writable
    if "read-speed" in wanted:
        paths.cache.mkdir(parents=True, exist_ok=True)
        # The baseline is the container's own filesystem, which no config path names: its temp dir.
        checks.append(
            measure_read_speed(
                {
                    f"bind mount {paths.cache.as_posix()}": paths.cache,
                    f"container {tempfile.gettempdir()}": Path(tempfile.gettempdir()),
                }
            )
        )
    if "nccl" in wanted and len(cuda.devices) >= 2:
        nccl = measure_nccl(world_size=len(cuda.devices))
        checks.append(nccl)
        ok &= nccl.completed
        if nccl.workaround:
            print(
                f"NCCL completed only with {nccl.workaround}; multi-GPU runs need it (NCCL section).",
                file=sys.stderr,
            )
    if "decode" in wanted:
        sample = sample_dir(paths.cache)
        decode = measure_decode(sample, read_index(sample))
        checks.append(decode)
        ok &= decode.ok
    markdown = render_report(checks)
    if args.out is None:
        print(markdown, end="")
    else:
        args.out.write_text(markdown, encoding="utf8")
        print(f"wrote {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
