"""Copy one Cache version into the RAM root (Cache in RAM), once per container start.

The `ram_cache` root of the `container` profile is a size-capped tmpfs that every container stop
empties; training reads the version from there when the copy is complete and from `D:` otherwise
(`rsna.data.cache.resolve_version`). Rerunning copies only missing or size-mismatched files. In
the Training Container, from the repo root:

    python scripts/copy_cache_to_ram.py                      # Cache v1, s256-mmpad-p005-995
    python scripts/copy_cache_to_ram.py --measure-read       # then time one read of the copy

Prints the files and GB copied, the time and the rate. `--measure-read` reads every array of the
version training would use once and prints its read rate (the first read after a copy is from RAM).
Exits 2 when the profile has no RAM root.
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.cache import copy_to_ram, read_index, resolve_version, version_name
from rsna.data.transform import TransformParams

CHUNK = 16 * 1024 * 1024


def main(argv: list[str] | None = None) -> int:
    """Copy, optionally measure. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", default=version_name(TransformParams()), help="Cache version name")
    parser.add_argument("--threads", type=int, default=4, help="concurrent file copies and reads")
    parser.add_argument("--measure-read", action="store_true", help="time one read of every array")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    if paths.ram_cache is None:
        print(
            f"profile {paths.profile!r} has no ram_cache; run this in the Training Container", file=sys.stderr
        )
        return 2

    start = time.perf_counter()
    report = copy_to_ram(paths.cache, paths.ram_cache, args.version, threads=args.threads)
    seconds = time.perf_counter() - start
    print(
        f"{args.version}: copied {report.copied} of {report.files} files, "
        f"{report.bytes_copied / 1e9:.2f} of {report.bytes_total / 1e9:.2f} GB "
        f"in {seconds:.0f} s ({report.bytes_copied / 1e6 / max(seconds, 1e-9):.0f} MB/s) "
        f"to {paths.ram_cache / args.version}"
    )
    if args.measure_read:
        directory = resolve_version(paths.cache, paths.ram_cache, args.version)
        files = [directory / rel for rel in read_index(directory)["array"].dropna()]
        start = time.perf_counter()
        with ThreadPoolExecutor(args.threads) as pool:
            total = sum(pool.map(read_all, files))
        seconds = time.perf_counter() - start
        print(
            f"read {len(files)} arrays, {total / 1e9:.2f} GB from {directory} "
            f"in {seconds:.1f} s ({total / 1e9 / max(seconds, 1e-9):.2f} GB/s)"
        )
    return 0


def read_all(path: Path) -> int:
    """Read `path` to the end; returns its bytes."""
    total = 0
    with path.open("rb", buffering=0) as f:
        while chunk := f.read(CHUNK):
            total += len(chunk)
    return total


if __name__ == "__main__":
    sys.exit(main())
