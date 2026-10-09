r"""Finish a Derived Label version: its Training Target version, and its one locked-split score.

Runs anywhere the Report Status table is (no LLM needed), after the full pass
`scripts/derive_labels.py --config <config> --studies all`:

    python scripts/write_derived_targets.py --config configs/labels/derived-v0.yaml \
        [--score-locked] [--split-seed 0]

Maps the Report Status table the config names (`<cache>/derived-labels/<statuses>/`, its own
version unless `statuses:` names an earlier one) to
Training Targets (`rsna.preprocess.report_status.statuses_to_targets`: Labelled Studies keep
their annotation, `weight_zero` applied) and stores them as the Training Target version of the
same name in `<cache>/targets/` (immutable: rerunning with an unchanged table is a no-op). Prints,
as Markdown, the failures, the status counts per Report language and the Derived Label prevalence
on Report-only Studies beside the Labelled. A version that maps an earlier version's statuses
also prints, per column, how many Studies differ from that version's stored Training Targets.

`--score-locked` then scores the version on the locked split once and appends it to the ledger
(`rsna.preprocess.reports.score_locked`), recording HEAD's commit; it prints the per-Finding
agreement and macro κ over all Findings and over those with weight 1 in the version. Commit
first (the ledger names the commit), and keep the output: the ledger stores only κ, and a
version cannot be scored twice.

Exits 2 when `train.csv` or the config is missing or unusable, 1 when the status table does not
cover every Report-only Study or fails validation, the stored version differs, or the version
already has a locked score, maps another version's statuses (that version is scored), or the repo
has no git commit.
"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.tables import FINDINGS, load_study_table
from rsna.data.targets import differences, load_targets, targets_path, write_targets
from rsna.preprocess.labelling import read_statuses, status_counts, status_dir
from rsna.preprocess.preprocessing_pass import head_commit
from rsna.preprocess.report_status import (
    load_labeller_config,
    mapped_statuses,
    prevalence,
    statuses_to_targets,
)
from rsna.preprocess.reports import markdown_table, score_locked


def main(argv: list[str] | None = None) -> int:
    """Map, write, summarise, optionally score. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True, help="configs/labels/<version>.yaml")
    parser.add_argument(
        "--score-locked", action="store_true", help="score the locked split (once per version)"
    )
    parser.add_argument("--split-seed", type=int, default=0, help="seed of the dev/locked split (default: 0)")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    try:
        config = load_labeller_config(args.config)
        study_table = load_study_table(paths.tables)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    statuses = read_statuses(status_dir(paths.cache, config.statuses))
    try:
        targets = statuses_to_targets(statuses, study_table, config)
        path = write_targets(targets, paths.cache, config.version, study_table)
    except (ValueError, FileExistsError) as error:
        print(f"{config.version}: {error}", file=sys.stderr)
        return 1

    _, by_language = status_counts(statuses)
    print(f"## {config.version}: {config.model}, definitions {config.definitions}\n")
    print(
        f"wrote {path}: {len(targets)} Studies, {len(statuses)} Report Statuses, "
        f"{by_language['failures'].sum()} failures\n"
    )
    print(markdown_table(by_language) + "\n")
    print(markdown_table(prevalence(targets, study_table)))

    if config.statuses != config.version and targets_path(paths.cache, config.statuses).is_file():
        changed = differences(load_targets(paths.cache, config.statuses, study_table), targets)
        print(f"\n### Differences from {config.statuses} (Studies per column)\n")
        print(markdown_table(changed.rename_axis("column").to_frame()) if len(changed) else "none")

    if args.score_locked:
        if config.statuses != config.version:
            print(
                f"{config.version}: maps {config.statuses}'s Report Statuses; the locked split scores "
                f"statuses, so score {config.statuses}",
                file=sys.stderr,
            )
            return 1
        commit = head_commit(paths.repo)
        if commit is None:
            print(
                f"{config.version}: no git commit at {paths.repo}; the ledger must name one", file=sys.stderr
            )
            return 1
        try:
            result = score_locked(
                mapped_statuses(statuses, config),
                study_table,
                config.version,
                paths.cache,
                commit=commit,
                date=datetime.now(UTC).strftime("%Y-%m-%d"),
                seed=args.split_seed,
            )
        except (ValueError, FileExistsError) as error:
            print(f"{config.version}: {error}", file=sys.stderr)
            return 1
        weighted = [f for f in FINDINGS if f not in config.weight_zero]
        print(f"\n### Locked split (seed {args.split_seed})\n")
        print(markdown_table(result.findings))
        print(
            f"\nlocked macro κ {result.macro_kappa:.3f} over {len(FINDINGS)} Findings, "
            f"{result.macro_kappa_over(weighted):.3f} over the {len(weighted)} with weight 1"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
