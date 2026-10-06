r"""Dev-split agreement of a labelling run with the annotations, and its rerun determinism.

Runs anywhere the Report Status table is (no LLM needed), after
`scripts/derive_labels.py --config <config> --studies dev`:

    python scripts/label_agreement.py --config configs/labels/derived-v0.yaml \
        [--split-seed 0] [--rerun <status dir>] [--disagreements]

Reads the Report Status table of the config's version from `<cache>/derived-labels/<version>/`,
maps it with the config's mapping (`rsna.preprocess.report_status.mapped_statuses`: no
annotation put back, `weight_zero` not applied) and prints, as Markdown, the agreement per
Finding on the dev split (`--split-seed` must match the run's) and macro κ. `--rerun` names a
second status directory of the same config (a copy of an earlier run) and prints the share of
changed status cells per Finding. The locked split is never scored here: that is
`rsna.preprocess.reports.score_locked`, once per version.

`--disagreements` also prints, per Finding, each dev Study where the mapped label and the
annotation differ, with the status and its evidence phrase. Evidence is Report text: it goes to
the terminal only, never into a committed file (spec story 2).

Exits 2 when `train.csv` or the config is missing or unusable, 1 when the status table lacks a
dev Study or the `--rerun` table shares no dev Study with it.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.tables import FINDINGS, load_study_table
from rsna.preprocess.labelling import read_statuses, status_counts, status_dir
from rsna.preprocess.report_status import (
    EVIDENCE_COLUMNS,
    STATUS_COLUMNS,
    load_labeller_config,
    mapped_statuses,
    status_changes,
)
from rsna.preprocess.reports import DEV, agreement, disagreements, split_labelled


def main(argv: list[str] | None = None) -> int:
    """Print the dev agreement (and the rerun changes). Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True, help="configs/labels/<version>.yaml")
    parser.add_argument("--split-seed", type=int, default=0, help="seed of the dev/locked split (default: 0)")
    parser.add_argument("--rerun", type=Path, default=None, help="status directory of a rerun to compare")
    parser.add_argument("--disagreements", action="store_true", help="print dev disagreements with evidence")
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
    statuses = read_statuses(status_dir(paths.cache, config.version))
    split = split_labelled(study_table, args.split_seed)
    dev = split.loc[split["split"] == DEV, "StudyInstanceUID"].tolist()
    dev_statuses = statuses[statuses["StudyInstanceUID"].astype(str).isin(dev)]
    mapped = mapped_statuses(dev_statuses, config)
    try:
        result = agreement(mapped, study_table, dev)
        changes = None if args.rerun is None else status_changes(dev_statuses, read_statuses(args.rerun))
    except ValueError as error:
        print(f"{config.version}: {error}", file=sys.stderr)
        return 1

    print(
        f"## {config.version}: {config.model}, definitions {config.definitions}, "
        f"dev split (seed {args.split_seed})\n"
    )
    print(_markdown(result.findings))
    print(
        f"\nmacro κ {result.macro_kappa:.3f} over {len(dev)} dev Studies, "
        f"{_failures(dev_statuses)} failures\n"
    )
    by_finding, _ = status_counts(dev_statuses)
    print(_markdown(by_finding))
    if changes is not None:
        print(f"\nchanged status cells against {args.rerun}: {changes.mean():.4f}\n")
        print(_markdown(changes.to_frame()))
    if args.disagreements:
        _print_disagreements(disagreements(mapped, study_table, dev), dev_statuses)
    return 0


def _markdown(frame: pd.DataFrame) -> str:
    def cell(value: object) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    header = [str(frame.index.name or ""), *map(str, frame.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    rows = zip(frame.index, frame.to_numpy().tolist(), strict=True)
    lines += ["| " + " | ".join([str(i), *map(cell, row)]) + " |" for i, row in rows]
    return "\n".join(lines)


def _failures(statuses: pd.DataFrame) -> int:
    return int((statuses["failure"].fillna("").astype(str) != "").sum())


def _print_disagreements(found: pd.DataFrame, statuses: pd.DataFrame) -> None:
    by_study = statuses.set_index(statuses["StudyInstanceUID"].astype(str))
    for finding, rows in found.groupby("Finding", sort=False):
        print(f"\n### {finding}")
        status_column, evidence_column = (
            STATUS_COLUMNS[FINDINGS.index(finding)],
            EVIDENCE_COLUMNS[FINDINGS.index(finding)],
        )
        for study, annotation in zip(rows["StudyInstanceUID"], rows["annotation"], strict=True):
            row = by_study.loc[study]
            # The UID's tail is enough to tell Studies apart in a terminal.
            print(
                f"- …{study[-12:]} [{row['language']}] annotation {int(annotation)}, "
                f"{row[status_column]}: {row[evidence_column]}"
            )


if __name__ == "__main__":
    sys.exit(main())
