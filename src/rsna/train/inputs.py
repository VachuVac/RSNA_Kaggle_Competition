"""Model input preparation on the GPU: the one place uint8 Cache values become floats.

The Dataset returns uint8 straight from the memory-mapped Cache (`rsna.data.dataset`); the
training loop and prediction pass every Study batch through `to_model_input` after moving it to
the device, so normalisation cannot drift between them (`.claude/rules/torch.md`).
"""

import torch

# ImageNet mean and std averaged over RGB: the three 2.5D channels are one grey scale, so they
# share one normalisation, which therefore commutes with building the channels in the model.
MEAN = 0.449
STD = 0.226


def to_model_input(series: torch.Tensor) -> torch.Tensor:
    """uint8 Series `(B, N, K, H, W)` -> float32 of the same shape, `(x / 255 - MEAN) / STD`."""
    return (series.float() / 255 - MEAN) / STD
