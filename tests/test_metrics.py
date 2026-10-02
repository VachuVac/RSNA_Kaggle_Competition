import math

import numpy as np
import pytest

from rsna.data.tables import FINDINGS
from rsna.train.metrics import macro_auc


def fixed_predictions():
    values = np.zeros((4, 12))
    weights = np.ones((4, 12))
    probs = np.full((4, 12), 0.5)
    values[:, 0] = [1, 0, 1, 0]
    probs[:, 0] = [0.9, 0.1, 0.4, 0.6]  # 3 of 4 positive-negative pairs ordered: 0.75
    values[:, 1] = [1, 0, 0.7, 1]  # 0.7 counts as positive; row 3 has weight 0
    weights[3, 1] = 0
    probs[:, 1] = [0.2, 0.5, 0.8, 0.0]  # 1 of 2 pairs ordered: 0.5
    return values, weights, probs


def test_macro_auc_averages_the_findings_with_both_classes():
    result = macro_auc(*fixed_predictions())

    assert result.macro == pytest.approx(0.625)
    assert result.per_finding["ACL"] == pytest.approx(0.75)
    assert result.per_finding["MCL"] == pytest.approx(0.5)


def test_findings_with_one_class_are_skipped_and_listed():
    result = macro_auc(*fixed_predictions())

    assert result.skipped == list(FINDINGS[2:])
    assert math.isnan(result.per_finding["Fracture"])


def test_macro_auc_is_nan_when_every_finding_is_skipped():
    values, weights, probs = fixed_predictions()

    assert math.isnan(macro_auc(values, weights * 0, probs).macro)
