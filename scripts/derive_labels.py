r"""Labelling run: read the train Reports with the local LLM and write a Report Status table.

Run in the `label` service, after `scripts/fetch_llm.py --model <id>`:

    python scripts/derive_labels.py --config configs/labels/derived-v0.yaml \
        [--studies dev|locked|all] [--limit N] [--batch 128] [--max-model-len 6144]

Reads `train.csv` from the profile's `tables`, selects the Studies (`dev` / `locked`: one side of
the split of the Labelled Studies, rebuilt from `--split-seed`; `all`: every train Study; then
the first `--limit`), checks the fetched weights' record against the config's `revision` and
`sha256`, loads the model in vLLM on the first visible GPU (GPU 3 in the `label` service) and
labels every selected Study not yet in `<cache>/derived-labels/<version>/` with the prompt of
`configs/labels/definitions/<definitions>.yaml`. Interrupt it at any time (Ctrl-C or `docker
stop`; the batch in flight is lost, exit 3); a rerun resumes.
Throughput, failures and status counts per Finding and language go to
`<repo>/logs/derive-labels-<version>.log` and to stderr; Report text and evidence never do.

Exits 2 when `train.csv`, the config or the weights are missing or unusable (a config whose
`statuses:` names another version is mapped, never labelled), 1 when the weights
or an earlier run in the same directory differ from the config.
"""

import argparse
import logging
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.tables import load_study_table
from rsna.preprocess.labelling import (
    definitions_path,
    load_definitions,
    run_labelling,
    status_dir,
    weights_problems,
)
from rsna.preprocess.llm import open_llm, read_llm_record
from rsna.preprocess.report_status import load_labeller_config
from rsna.preprocess.reports import split_labelled
from rsna.run_queue import EXIT_STOPPED, sigterm_as_ctrl_c

log = logging.getLogger("derive_labels")


def main(argv: list[str] | None = None) -> int:
    """Select, check, load, label. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True, help="configs/labels/<version>.yaml")
    parser.add_argument("--studies", choices=("dev", "locked", "all"), default="all", help="default: all")
    parser.add_argument("--limit", type=int, default=None, help="only the first N selected Studies")
    parser.add_argument("--split-seed", type=int, default=0, help="seed of the dev/locked split (default: 0)")
    parser.add_argument("--batch", type=int, default=128, help="Reports per engine call and per part")
    parser.add_argument("--max-model-len", type=int, default=6144, help="context in tokens (default: 6144)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92, help="share vLLM may claim")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    try:
        config = load_labeller_config(args.config)
        if config.statuses != config.version:
            raise ValueError(
                f"{args.config} maps the Report Statuses of {config.statuses}; label with that "
                "version's config, then map with scripts/write_derived_targets.py"
            )
        definitions = load_definitions(definitions_path(args.config.parent, config.definitions))
        study_table = load_study_table(paths.tables)
        if paths.weights is None:
            raise FileNotFoundError(f"profile {paths.profile!r} has no weights directory")
        record = read_llm_record(paths.weights, config.model)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    problems = weights_problems(record, config)
    if problems:
        print(f"{config.model}: {'; '.join(problems)}", file=sys.stderr)
        return 1

    if args.studies == "all":
        studies = study_table["StudyInstanceUID"].astype(str).tolist()
    else:
        split = split_labelled(study_table, args.split_seed)
        studies = split.loc[split["split"] == args.studies, "StudyInstanceUID"].tolist()
    studies = studies[: args.limit]

    _configure_logging(paths.repo / "logs" / f"derive-labels-{config.version}.log")
    log.info("derive_labels.py %s", " ".join(sys.argv[1:] if argv is None else argv))
    log.info("model %s @ %s, weights hash %s", config.model, record["revision"], record["hash"])
    try:
        with sigterm_as_ctrl_c():
            engine = open_llm(
                paths.weights,
                config.model,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
            )
            summary = run_labelling(
                study_table,
                studies,
                config=config,
                engine=engine,
                definitions=definitions,
                out_dir=status_dir(paths.cache, config.version),
                batch_size=args.batch,
            )
    except ValueError as error:
        log.error("%s", error)
        return 1
    except KeyboardInterrupt:
        log.warning("stopped; rerun the same command to resume")
        return EXIT_STOPPED
    print(
        f"{status_dir(paths.cache, config.version)}: {summary.labelled} labelled, {summary.skipped} "
        f"already there, {summary.failures} failures"
    )
    return 0


def _configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf8"), logging.StreamHandler()],
    )


if __name__ == "__main__":
    sys.exit(main())
