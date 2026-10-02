import pytest
import yaml

from rsna.train.config import dump_config, experiment_id, load_config

BASE = """
paths_profile: container
data:
  cache_version: s256
  targets: ???
  slices_per_series: 24
train:
  epochs: 10
  lr: [1, 2]
"""


@pytest.fixture
def base(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(BASE, encoding="utf8")
    return path


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf8")
    return path


def test_experiment_values_override_base_values_key_by_key(tmp_path, base):
    exp = write(tmp_path, "005-smoke.yaml", "data:\n  targets: labelled-only\ntrain:\n  epochs: 1\n")

    cfg = load_config(exp, base)

    assert cfg == {
        "paths_profile": "container",
        "data": {"cache_version": "s256", "targets": "labelled-only", "slices_per_series": 24},
        "train": {"epochs": 1, "lr": [1, 2]},
    }


def test_a_required_value_left_unset_is_refused_by_its_dotted_key(tmp_path, base):
    exp = write(tmp_path, "005-smoke.yaml", "train:\n  epochs: 1\n")

    with pytest.raises(ValueError, match=r"data\.targets"):
        load_config(exp, base)


def test_a_key_the_base_does_not_define_is_refused(tmp_path, base):
    exp = write(tmp_path, "005-smoke.yaml", "data:\n  targets: x\n  slices_per_seires: 8\n")

    with pytest.raises(ValueError, match=r"data\.slices_per_seires"):
        load_config(exp, base)


def test_experiment_id_is_the_config_file_stem(tmp_path):
    assert experiment_id(tmp_path / "005-smoke.yaml") == "005-smoke"


def test_a_config_file_not_named_nnn_slug_is_refused(tmp_path):
    with pytest.raises(ValueError, match="NNN-slug"):
        experiment_id(tmp_path / "smoke.yaml")


def test_dumped_config_reads_back_equal(tmp_path):
    cfg = {"data": {"targets": "labelled-only"}, "train": {"lr": [1e-4, 5e-5]}}

    path = dump_config(cfg, tmp_path / "run")

    assert yaml.safe_load(path.read_text(encoding="utf8")) == cfg
