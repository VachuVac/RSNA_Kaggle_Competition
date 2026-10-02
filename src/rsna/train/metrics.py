"""The competition metric on Training Targets: macro ROC AUC over the 12 Findings.

Owns how soft and masked Training Targets are scored: per Finding, only Studies with weight > 0
count, values are binarised at 0.5, and a Finding with one class among them is skipped and
listed. Used for fold validation, OOF and the experiment report (`rsna.train.run`). Torch-free.
"""

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from rsna.data.tables import FINDINGS

POSITIVE_FROM = 0.5


@dataclass(frozen=True)
class AucResult:
    """The score of one set of predictions.

    `macro` is NaN when every Finding is skipped; `per_finding` holds NaN for a skipped Finding;
    `skipped` lists them in `FINDINGS` order.
    """

    macro: float
    per_finding: dict[str, float]
    skipped: list[str]


def macro_auc(values: np.ndarray, weights: np.ndarray, probs: np.ndarray) -> AucResult:
    """Score predicted probabilities against Training Targets.

    `values`, `weights`, `probs` are `(n_studies, 12)` in `FINDINGS` order.
    """
    per_finding, skipped = {}, []
    for j, finding in enumerate(FINDINGS):
        scored = weights[:, j] > 0
        labels = values[scored, j] >= POSITIVE_FROM
        if labels.all() or not labels.any():
            per_finding[finding] = math.nan
            skipped.append(finding)
            continue
        per_finding[finding] = float(roc_auc_score(labels, probs[scored, j]))
    scores = [a for a in per_finding.values() if not math.isnan(a)]
    return AucResult(float(np.mean(scores)) if scores else math.nan, per_finding, skipped)
