import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.tables import FINDINGS
from rsna.preprocess.report_status import EVIDENCE_COLUMNS, STATUS_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "write_derived_targets.py"
CONFIG = """
model: {id: org/model-7b, revision: abc123, sha256: 0123abcd}
definitions: v0
decoding: {temperature: 0.0, max_tokens: 256, max_attempts: 3}
mapping:
  present: {value: 1, weight: 1}
  absent: {value: 0, weight: 1}
  not mentioned: {value: 0, weight: 1}
  uncertain: {value: 0, weight: 0}
weight_zero: [ACL]
"""
REPORT_ONLY = ["2.0", "2.1", "2.2", "2.3"]


def study_table() -> pd.DataFrame:
    """24 Labelled Studies (each Finding positive in 8) and 4 Report-only ones; invented Reports."""
    rows = []
    for i in range(24):
        row = {"StudyInstanceUID": f"1.2.{i:02d}", "Report": "The knee shows a tear of the meniscus."}
        row.update({finding: float((i + 5 * k) % 3 == 0) for k, finding in enumerate(FINDINGS)})
        rows.append(row)
    rows += [
        {"StudyInstanceUID": s, "Report": "Normal knee.", **dict.fromkeys(FINDINGS, np.nan)}
        for s in REPORT_ONLY
    ]
    return pd.DataFrame(rows)


def statuses(studies: pd.DataFrame) -> pd.DataFrame:
    """Labelled: present for 1, absent for 0, but ACL absent everywhere. Report-only: MCL present
    in the first, uncertain in the second, absent in the rest; every other Finding absent."""
    rows = []
    for _, study in studies.iterrows():
        uid = study["StudyInstanceUID"]
        row = {
            "StudyInstanceUID": uid,
            "language": "en",
            "model": "org/model-7b",
            "attempts": 1,
            "failure": "",
        }
        for finding, status, evidence in zip(FINDINGS, STATUS_COLUMNS, EVIDENCE_COLUMNS, strict=True):
            row[status] = "present" if study[finding] == 1.0 and finding != "ACL" else "absent"
            row[evidence] = "invented phrase"
        if uid in REPORT_ONLY:
            row["MCL status"] = {"2.0": "present", "2.1": "uncertain"}.get(uid, "absent")
        rows.append(row)
    return pd.DataFrame(rows)


def setup(tmp_path: Path, status_table: pd.DataFrame | None = None) -> Path:
    tables = tmp_path / "cache" / "tables"
    tables.mkdir(parents=True)
    studies = study_table()
    studies.to_csv(tables / "train.csv", index=False)
    parts = tmp_path / "cache" / "derived-labels" / "derived-v9" / "parts"
    parts.mkdir(parents=True)
    (statuses(studies) if status_table is None else status_table).to_parquet(
        parts / "part-00000.parquet", index=False
    )
    config = tmp_path / "labels" / "derived-v9.yaml"
    config.parent.mkdir()
    config.write_text(CONFIG, encoding="utf8")
    return config


def run(paths_yaml: Path, config: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--config", str(config), "--profile", "synthetic"]
    cmd += ["--paths", str(paths_yaml), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def commit(repo: Path) -> None:
    # The image's system hook runs the project's pre-commit config, which this throwaway repo lacks.
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    git += ["-c", f"core.hooksPath={repo / 'no-hooks'}"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "c"], check=True)


def ledger(tmp_path: Path) -> list[dict]:
    path = tmp_path / "cache" / "derived-labels" / "locked-ledger.jsonl"
    return (
        [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    )


def test_targets_are_written_as_the_config_version(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path)

    result = run(synthetic_paths_yaml, config)

    assert result.returncode == 0, result.stderr
    targets = pd.read_parquet(tmp_path / "cache" / "targets" / "derived-v9.parquet")
    mcl = targets.set_index("StudyInstanceUID").loc[REPORT_ONLY, ["MCL", "MCL weight"]]
    assert mcl.to_numpy().tolist() == [[1.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 1.0]]


def test_report_only_prevalence_is_printed_beside_the_labelled(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path)

    result = run(synthetic_paths_yaml, config)

    # MCL: 8 of 24 Labelled positive; 1 of the 3 weighted Report-only Studies, 3 of 4 weighted.
    assert "| MCL | 0.333 | 0.333 | 0.750 |" in result.stdout


def test_rewriting_an_unchanged_version_succeeds(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path)
    run(synthetic_paths_yaml, config)

    result = run(synthetic_paths_yaml, config)

    assert result.returncode == 0, result.stderr


def test_unfinished_pass_exits_1(tmp_path, synthetic_paths_yaml):
    table = statuses(study_table())
    config = setup(tmp_path, table[table["StudyInstanceUID"] != "2.3"])

    result = run(synthetic_paths_yaml, config)

    assert result.returncode == 1
    assert "Report-only Studies have no Report Status" in result.stderr
    assert not (tmp_path / "cache" / "targets" / "derived-v9.parquet").exists()


def test_locked_split_is_not_scored_without_the_flag(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path)

    run(synthetic_paths_yaml, config)

    assert ledger(tmp_path) == []


def test_locked_score_goes_to_the_ledger(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path)
    commit(tmp_path)

    result = run(synthetic_paths_yaml, config, "--score-locked")

    assert result.returncode == 0, result.stderr
    [entry] = ledger(tmp_path)
    assert entry["version"] == "derived-v9"
    assert entry["kappa"]["ACL"] == 0.0
    assert entry["kappa"]["MCL"] == 1.0


def test_locked_macro_kappa_is_printed_over_all_findings_and_over_the_weighted_ones(
    tmp_path, synthetic_paths_yaml
):
    config = setup(tmp_path)
    commit(tmp_path)

    result = run(synthetic_paths_yaml, config, "--score-locked")

    # ACL (weight 0 in the config) has κ 0, the other 11 κ 1.
    assert "locked macro κ 0.917 over 12 Findings, 1.000 over the 11 with weight 1" in result.stdout


def test_second_locked_score_of_a_version_exits_1(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path)
    commit(tmp_path)
    run(synthetic_paths_yaml, config, "--score-locked")

    result = run(synthetic_paths_yaml, config, "--score-locked")

    assert result.returncode == 1
    assert "already has a locked-split score" in result.stderr
    assert len(ledger(tmp_path)) == 1


def test_locked_split_is_not_scored_without_a_git_commit(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path)

    result = run(synthetic_paths_yaml, config, "--score-locked")

    assert result.returncode == 1
    assert "no git commit" in result.stderr
    assert ledger(tmp_path) == []


def borrowing_config(tmp_path: Path) -> Path:
    config = tmp_path / "labels" / "derived-v9s.yaml"
    config.write_text(CONFIG.replace("weight_zero: [ACL]", "weight_zero: []") + "statuses: derived-v9\n")
    return config


def test_a_config_naming_another_versions_statuses_maps_that_table(tmp_path, synthetic_paths_yaml):
    setup(tmp_path)

    result = run(synthetic_paths_yaml, borrowing_config(tmp_path))

    assert result.returncode == 0, result.stderr
    targets = pd.read_parquet(tmp_path / "cache" / "targets" / "derived-v9s.parquet")
    acl = targets.set_index("StudyInstanceUID").loc[REPORT_ONLY, ["ACL", "ACL weight"]]
    assert acl.to_numpy().tolist() == [[0.0, 1.0]] * 4
    assert set(targets["source"]) == {"annotation", "derived:derived-v9s"}


def test_differences_from_the_version_whose_statuses_it_maps_are_printed(tmp_path, synthetic_paths_yaml):
    run(synthetic_paths_yaml, setup(tmp_path))

    result = run(synthetic_paths_yaml, borrowing_config(tmp_path))

    # ACL had weight 0 on the 4 Report-only Studies in derived-v9; source names the version.
    assert "| ACL weight | 4 |" in result.stdout
    assert "| source | 4 |" in result.stdout
    assert "| MCL" not in result.stdout.split("Differences from derived-v9")[1].split("##")[0]


def test_a_config_naming_another_versions_statuses_is_not_scored_on_the_locked_split(
    tmp_path, synthetic_paths_yaml
):
    setup(tmp_path)
    commit(tmp_path)

    result = run(synthetic_paths_yaml, borrowing_config(tmp_path), "--score-locked")

    assert result.returncode == 1
    assert "score derived-v9" in result.stderr
    assert ledger(tmp_path) == []
