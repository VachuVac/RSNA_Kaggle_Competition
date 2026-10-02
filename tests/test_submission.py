import pandas as pd
import pytest

from rsna.data.tables import FINDINGS
from rsna.infer.submission import validate_submission, write_submission

HEADER = ["StudyInstanceUID", *FINDINGS]
STUDIES = pd.DataFrame({"StudyInstanceUID": ["1.1", "2.2"]})
SAMPLE_HEADER_LINE = (
    "StudyInstanceUID,ACL,MCL,Medial Meniscus,Lateral Meniscus,Medial OA,Lateral OA,PF OA,"
    "Effusion,Synovitis,Baker's,Contusion,Fracture"
)


def submission(values=((0.1,) * 12, (0.9,) * 12), studies=("1.1", "2.2")):
    return pd.DataFrame([[s, *v] for s, v in zip(studies, values, strict=True)], columns=HEADER)


def test_a_valid_submission_passes():
    validate_submission(submission(), STUDIES, HEADER)


def test_written_submission_has_the_sample_header_and_reads_back(tmp_path):
    path = tmp_path / "submission.csv"

    write_submission(submission(), path, STUDIES, HEADER)

    assert path.read_text(encoding="utf8").splitlines()[0] == SAMPLE_HEADER_LINE
    back = pd.read_csv(path, dtype={"StudyInstanceUID": str})
    assert back["StudyInstanceUID"].tolist() == ["1.1", "2.2"]
    assert back["Fracture"].tolist() == [0.1, 0.9]


def test_another_header_is_refused():
    table = submission().rename(columns={"Baker's": "Bakers"})

    with pytest.raises(ValueError, match="header"):
        validate_submission(table, STUDIES, HEADER)


def test_a_missing_study_is_refused_and_named():
    with pytest.raises(ValueError, match="missing.*2.2"):
        validate_submission(submission(values=[(0.1,) * 12], studies=["1.1"]), STUDIES, HEADER)


def test_an_extra_study_is_refused_and_named():
    table = submission(values=[(0.1,) * 12] * 3, studies=["1.1", "2.2", "3.3"])

    with pytest.raises(ValueError, match="not in the test table.*3.3"):
        validate_submission(table, STUDIES, HEADER)


def test_a_duplicate_study_is_refused():
    table = submission(values=[(0.1,) * 12] * 3, studies=["1.1", "2.2", "2.2"])

    with pytest.raises(ValueError, match="duplicate"):
        validate_submission(table, STUDIES, HEADER)


@pytest.mark.parametrize("bad", [1.01, -0.1, float("nan")])
def test_a_value_outside_zero_to_one_or_nan_is_refused(bad):
    table = submission(values=[(0.1,) * 11 + (bad,), (0.9,) * 12])

    with pytest.raises(ValueError, match="Fracture"):
        validate_submission(table, STUDIES, HEADER)


def test_a_refused_submission_is_not_written(tmp_path):
    path = tmp_path / "submission.csv"

    with pytest.raises(ValueError):
        write_submission(submission(values=[(2.0,) * 12] * 2), path, STUDIES, HEADER)

    assert not path.exists()
