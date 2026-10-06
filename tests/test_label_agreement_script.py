import subprocess
import sys
from pathlib import Path

import pandas as pd

from rsna.data.tables import FINDINGS
from rsna.preprocess.report_status import EVIDENCE_COLUMNS, STATUS_COLUMNS
from rsna.preprocess.reports import DEV, split_labelled

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "label_agreement.py"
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


def study_table() -> pd.DataFrame:
    """24 Labelled Studies with invented one-line Reports; each Finding positive in 8."""
    rows = []
    for i in range(24):
        row = {"StudyInstanceUID": f"1.2.{i:02d}", "Report": "The knee shows a tear of the meniscus."}
        row.update({finding: float((i + 5 * k) % 3 == 0) for k, finding in enumerate(FINDINGS)})
        rows.append(row)
    return pd.DataFrame(rows)


def faithful_statuses(studies: pd.DataFrame) -> pd.DataFrame:
    """Statuses that agree with every annotation: present for 1, absent for 0."""
    rows = []
    for _, study in studies.iterrows():
        row = {"StudyInstanceUID": study["StudyInstanceUID"], "language": "en", "model": "org/model-7b"}
        row |= {"attempts": 1, "failure": ""}
        for finding, status, evidence in zip(FINDINGS, STATUS_COLUMNS, EVIDENCE_COLUMNS, strict=True):
            row[status] = "present" if study[finding] == 1.0 else "absent"
            row[evidence] = "invented phrase"
        rows.append(row)
    return pd.DataFrame(rows)


def setup(tmp_path: Path, statuses: pd.DataFrame) -> Path:
    tables = tmp_path / "cache" / "tables"
    tables.mkdir(parents=True)
    study_table().to_csv(tables / "train.csv", index=False)
    write_statuses(tmp_path / "cache" / "derived-labels" / "derived-v9", statuses)
    config = tmp_path / "labels" / "derived-v9.yaml"
    config.parent.mkdir()
    config.write_text(CONFIG, encoding="utf8")
    return config


def first_dev_study() -> str:
    split = split_labelled(study_table(), 0)
    return split.loc[split["split"] == DEV, "StudyInstanceUID"].iloc[0]


def write_statuses(directory: Path, statuses: pd.DataFrame) -> None:
    (directory / "parts").mkdir(parents=True)
    statuses.to_parquet(directory / "parts" / "part-00000.parquet", index=False)


def run(paths_yaml: Path, config: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--config", str(config), "--profile", "synthetic"]
    cmd += ["--paths", str(paths_yaml), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_faithful_statuses_give_macro_kappa_1(tmp_path, synthetic_paths_yaml):
    config = setup(tmp_path, faithful_statuses(study_table()))

    result = run(synthetic_paths_yaml, config)

    assert result.returncode == 0, result.stderr
    assert "macro κ 1.000 over 12 dev Studies, 0 failures" in result.stdout


def test_status_table_without_a_dev_study_exits_1(tmp_path, synthetic_paths_yaml):
    statuses = faithful_statuses(study_table())
    first_dev = first_dev_study()
    config = setup(tmp_path, statuses[statuses["StudyInstanceUID"] != first_dev])

    result = run(synthetic_paths_yaml, config)

    assert result.returncode == 1
    assert "no Derived Label row" in result.stderr


def test_rerun_prints_the_share_of_changed_status_cells(tmp_path, synthetic_paths_yaml):
    statuses = faithful_statuses(study_table())
    config = setup(tmp_path, statuses)
    first_dev = first_dev_study()
    rerun = statuses.copy()
    rerun.loc[rerun["StudyInstanceUID"] == first_dev, "MCL status"] = "uncertain"
    write_statuses(tmp_path / "rerun", rerun)

    result = run(synthetic_paths_yaml, config, "--rerun", str(tmp_path / "rerun"))

    assert result.returncode == 0, result.stderr
    assert f"changed status cells against {tmp_path / 'rerun'}: 0.0069" in result.stdout  # 1 of 12 × 12


def test_rerun_without_a_common_study_exits_1(tmp_path, synthetic_paths_yaml):
    statuses = faithful_statuses(study_table())
    config = setup(tmp_path, statuses)
    write_statuses(tmp_path / "rerun", statuses[statuses["StudyInstanceUID"] == "none"])

    result = run(synthetic_paths_yaml, config, "--rerun", str(tmp_path / "rerun"))

    assert result.returncode == 1
    assert "no Study in common" in result.stderr
