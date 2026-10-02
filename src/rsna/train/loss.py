"""The training loss: binary cross-entropy weighted by the Training Target weights.

Sum of weight x BCE over the sum of the weights, with no `pos_weight`, so a weight-0 Finding
contributes neither loss nor gradient and soft values are learned as given (spec story 41).
The normaliser can be the weight sum of the whole global batch, so micro-batches with gradient
accumulation add up to the same update as one batch.
"""

import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def weighted_bce(
    logits: torch.Tensor, values: torch.Tensor, weights: torch.Tensor, weight_sum: torch.Tensor | None = None
) -> torch.Tensor:
    """Scalar loss: sum(weights x BCE(logits, values)) / `weight_sum` (default: `weights.sum()`).

    `logits`, `values` (in [0, 1]) and `weights` are `(B, 12)`; computed in float32.
    """
    bce = binary_cross_entropy_with_logits(logits.float(), values.float(), reduction="none")
    normaliser = weights.sum() if weight_sum is None else weight_sum
    return (bce * weights).sum() / normaliser
