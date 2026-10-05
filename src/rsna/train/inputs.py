"""Model input preparation on the GPU: the one place uint8 Cache values become floats.

The Dataset returns uint8 straight from the memory-mapped Cache (`rsna.data.dataset`); the
training loop and prediction pass every Study batch through `to_model_input` after moving it to
the device, so normalisation cannot drift between them (`.claude/rules/torch.md`). Training
batches also pass their augmentation parameters, applied here between the scaling to [0, 1] and
the normalisation (`rsna.train.augment`).
"""

from collections.abc import Mapping

import torch

from rsna.train.augment import augment

# ImageNet mean and std averaged over RGB: the three 2.5D channels are one grey scale, so they
# share one normalisation, which therefore commutes with building the channels in the model.
MEAN = 0.449
STD = 0.226


def to_model_input(
    series: torch.Tensor, augmentation: Mapping[str, torch.Tensor] | None = None
) -> torch.Tensor:
    """uint8 Series `(B, N, K, H, W)` -> float32 of the same shape, `(x / 255 - MEAN) / STD`.

    `augmentation`: a training batch's parameters on the same device (`rsna.train.augment`),
    applied to `x / 255`; `None` (evaluation, inference) applies nothing.
    """
    unit = series.float() / 255
    if augmentation is not None:
        unit = augment(unit, augmentation)
    return (unit - MEAN) / STD
