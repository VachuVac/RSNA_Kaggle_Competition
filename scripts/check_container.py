"""Check the Training Container and print the report as Markdown.

Run inside the container (env/docker/README.md has the start command):

    python scripts/check_container.py [--out path.md]

Sections: CUDA (availability, devices, torch and CUDA versions), write access (can the
current user create and delete a file in the profile's repo directory, with what owner and
mode) and read speed (small-file and sequential reads, two passes, in the profile's Cache
directory against the container's own /tmp). Creates and removes one probe file in the repo root
and a scratch directory of ~1.7 GB in each read-speed location; the read-speed section takes a
few minutes. Exits 1 when CUDA is unavailable or the repo is not writable, so a failed check is
visible in a shell.
"""

import argparse
import sys
import tempfile
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.container_check import measure_cuda, measure_read_speed, measure_write_access, render_report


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
    markdown = render_report([cuda, write, read_speed])
    if args.out is None:
        print(markdown, end="")
    else:
        args.out.write_text(markdown, encoding="utf8")
        print(f"wrote {args.out}")
    return 0 if cuda.available and write.writable else 1


if __name__ == "__main__":
    sys.exit(main())
