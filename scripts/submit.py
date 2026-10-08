r"""Submit a candidate: the one command that takes a built bundle to a competition entry.

Run on the host (Windows), in the Prep Env, which has the Kaggle token the download used
(`~/.kaggle/kaggle.json`; the containers hold none, ADR-0007). The Container Agent has already
trained, built the bundle from a commit (`scripts/build_bundle.py --experiment <id>`, which writes
`bundle/` on the shared `D:` repo) and checked it with the validate-submission skill. From
`D:\Vachuskuv_pruser\RSNA` in PowerShell:

    conda activate D:\Vachuskuv_pruser\envs\rsna-prep
    python scripts/submit.py --dry-run     # what would be uploaded, pushed and submitted
    python scripts/submit.py               # do it (minutes to upload ~0.6 GB, then the run)

It uploads new versions of the private datasets `<you>/rsna-knee-code`, `rsna-knee-wheels` and
`rsna-knee-checkpoints`, skipping any whose contents did not change since the last upload
(`logs/submit.state.json`); pushes `notebooks/submission.ipynb` at the bundle's commit as a new
version of `<you>/rsna-knee-submission` (internet off, GPU T4 x2, pinned to its original Kaggle
Runtime); waits for that version's run on the placeholder test set; and submits it to the
competition (`rsna.submit`). Progress goes to `logs/submit.log` and the console.

Your part: run the command, and when it prints "submit by hand", do the four clicks it lists
(Kaggle may refuse a scripted code-competition submission). The score arrives when Kaggle's rerun
on the hidden test set ends; `python scripts/submit.py --status` lists the latest submissions with
their public scores. Paste that line and the notebook version's run time to the Container Agent,
which records them in the experiment note.

Other uses: `--version N` submits an already-run notebook version (after a timeout or a fix on
the web site); `--message` replaces the default description (experiments, commit, proxies).
Exits 0 when submitted or when the clicks are printed, 1 when an upload or the notebook run
failed, 2 when the bundle is refused (missing, or built from uncommitted code).
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.submit import NOTEBOOK, KaggleApiClient, plan_submission, submit_candidate, submit_version

EXIT_CODES = {"submitted": 0, "manual": 0, "failed": 1}


def main(argv: list[str] | None = None) -> int:
    """Plan, then submit (or only describe, with `--dry-run`). Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help="describe the plan; contact no one")
    parser.add_argument("--version", type=int, default=None, help="submit this notebook version only")
    parser.add_argument("--status", action="store_true", help="list the latest submissions and scores")
    parser.add_argument("--message", default=None, help="submission description (default: from the bundle)")
    parser.add_argument("--owner", default="<your Kaggle user>", help="Kaggle user shown by --dry-run")
    parser.add_argument("--bundle", type=Path, default=None, help="bundle root (default: <repo>/bundle)")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    repo = load_paths(args.profile, args.paths).repo
    bundle = args.bundle or repo / "bundle"
    state_file = repo / "logs" / "submit.state.json"
    if args.version is not None and args.message is None:
        print("--version needs --message (the description shown on the leaderboard)", file=sys.stderr)
        return 2
    try:
        if args.dry_run:
            print(plan_submission(bundle, state_file, owner=args.owner).describe())
            return 0
        log = _logger(repo / "logs" / "submit.log")
        return _with_kaggle(args, repo, bundle, state_file, log)
    except (FileNotFoundError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


def _with_kaggle(
    args: argparse.Namespace, repo: Path, bundle: Path, state_file: Path, log: logging.Logger
) -> int:
    try:
        kaggle = KaggleApiClient()
        if args.status:
            for row in kaggle.submissions():
                print(
                    f"{row['date']}  {row['status']:<8}  public {row['public_score']}  {row['description']}"
                )
            return 0
        if args.version is not None:
            result = submit_version(
                kaggle, owner=kaggle.username, version=args.version, message=args.message, log=log
            )
        else:
            try:
                plan = plan_submission(bundle, state_file, owner=kaggle.username)
            except (FileNotFoundError, ValueError) as error:
                print(f"refused: {error}", file=sys.stderr)
                return 2
            log.info("submit.py\n%s", plan.describe())
            result = submit_candidate(
                plan,
                kaggle,
                stage=bundle / "upload",
                notebook=_notebook_at(repo, plan.commit),
                state_file=state_file,
                log=log,
                message=args.message,
            )
    except (RuntimeError, ValueError) as error:  # no credential, or Kaggle refused a call
        log.error("failed: %s", error)
        return 1
    (log.info if result.status != "failed" else log.error)("%s: %s", result.status, result.message)
    return EXIT_CODES[result.status]


def _notebook_at(repo: Path, commit: str) -> str:
    # The notebook of the bundle's commit, not of the working tree, so it matches the code dataset.
    command = ["git", "-C", str(repo), "show", f"{commit}:{NOTEBOOK.as_posix()}"]
    return subprocess.run(command, capture_output=True, text=True, check=True, encoding="utf8").stdout


def _logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf8"), logging.StreamHandler()],
    )
    return logging.getLogger("submit")


if __name__ == "__main__":
    sys.exit(main())
