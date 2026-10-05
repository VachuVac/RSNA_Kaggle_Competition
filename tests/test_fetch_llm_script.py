import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_llm.py"
REPO = "org/model-7b"


def run(yaml: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--model",
        REPO,
        "--profile",
        "synthetic",
        "--paths",
        str(yaml),
        *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def with_weights(paths_yaml: Path, weights: Path) -> Path:
    with paths_yaml.open("a", encoding="utf8") as f:
        f.write(f"  weights: '{weights.as_posix()}'\n")
    return paths_yaml


def write_recorded_model(weights: Path, recorded_sha: str) -> None:
    model = weights / "llm" / "org__model-7b"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    record = {
        "repo_id": REPO,
        "revision": "c0ffee",
        "files": {"config.json": recorded_sha},
        "bytes": 2,
        "hash": "h",
    }
    (weights / "llm" / "org__model-7b.json").write_text(json.dumps(record))


def test_script_exits_2_without_a_weights_directory(synthetic_paths_yaml):
    assert run(synthetic_paths_yaml).returncode == 2


def test_verify_exits_1_when_a_file_differs_from_its_record(tmp_path, synthetic_paths_yaml):
    write_recorded_model(tmp_path / "weights", "0" * 64)

    result = run(with_weights(synthetic_paths_yaml, tmp_path / "weights"), "--verify")

    assert result.returncode == 1
    assert "changed: config.json" in result.stderr


def test_verify_prints_the_record_of_untouched_weights(tmp_path, synthetic_paths_yaml):
    sha_of_empty_json = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    write_recorded_model(tmp_path / "weights", sha_of_empty_json)

    result = run(with_weights(synthetic_paths_yaml, tmp_path / "weights"), "--verify")

    assert result.returncode == 0, result.stderr
    assert "org/model-7b @ c0ffee" in result.stdout
