"""GPU augmentation: applies the parameters a Study drew on the CPU (`rsna.data.dataset`).

Called by `rsna.train.inputs.to_model_input` on the float batch in [0, 1], before normalisation,
in a fixed order: the mirror (each Series along its own axis), brightness/contrast (clipped to
[0, 1]), shift-scale-rotate (one affine for all Slices of a Series, bilinear, zero fill that stays
black) and coarse dropout (boxes zeroed on every Slice). It always runs in float32, also inside a
bf16 autocast region, where `affine_grid` would otherwise snap sample positions to a ~0.6 px
lattice at 256. Identity parameters leave a Series bit for bit unchanged, so padding Series and
Series that drew no transform pass through. Nothing here draws.
"""

import math
from collections.abc import Mapping

import torch
from torch.nn.functional import affine_grid, grid_sample

from rsna.data.dataset import IDENTITY_AFFINE, MIRROR_H, MIRROR_SLICES, MIRROR_W


def augment(series: torch.Tensor, params: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Augment float Series `(B, N, K, H, W)` in [0, 1] with `params`; returns float32, same shape.

    `params` holds a collated training batch's parameters on the same device (`(B, N, ...)`,
    `rsna.data.dataset.collate_studies`): `mirror_axis` int64, `affine` (degrees, scale, shift
    x, shift y; a positive shift moves the content right and down), `intensity` (brightness,
    contrast), `dropout` (`(B, N, holes, 4)`: y0, x0, height, width as fractions of the side).
    """
    with torch.autocast(series.device.type, enabled=False):
        series = _mirror(series.float(), params["mirror_axis"])
        brightness, contrast = params["intensity"].float().unbind(-1)
        series = (series * contrast[..., None, None, None] + brightness[..., None, None, None]).clamp(0, 1)
        series = _affine(series, params["affine"].float())
        return _dropout(series, params["dropout"])


def _mirror(series: torch.Tensor, mirror_axis: torch.Tensor) -> torch.Tensor:
    for axis in (MIRROR_SLICES, MIRROR_H, MIRROR_W):
        chosen = (mirror_axis == axis)[..., None, None, None]
        series = torch.where(chosen, series.flip(2 + axis), series)
    return series


def _affine(series: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
    b, n, k, h, w = series.shape
    degrees, scale, shift_x, shift_y = affine.reshape(b * n, 4).unbind(-1)
    angle = degrees * (math.pi / 180)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    # affine_grid maps output to input coordinates in [-1, 1]: a shift of t sides is 2t there.
    theta = torch.stack(
        [torch.stack([cos, -sin, -2 * shift_x], -1), torch.stack([sin, cos, -2 * shift_y], -1)], -2
    )
    flat = series.reshape(b * n, k, h, w)
    grid = affine_grid(theta.to(flat.dtype), [b * n, k, h, w], align_corners=False)
    moved = grid_sample(flat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    identity = (affine == affine.new_tensor(IDENTITY_AFFINE)).all(-1).reshape(b * n, 1, 1, 1)
    return torch.where(identity, flat, moved).reshape(b, n, k, h, w)


def _dropout(series: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    h, w = series.shape[-2:]
    y0, x0, height, width = boxes.unbind(-1)  # (B, N, holes)
    ys = (torch.arange(h, device=series.device) + 0.5) / h  # pixel centres
    xs = (torch.arange(w, device=series.device) + 0.5) / w
    in_y = (ys >= y0[..., None]) & (ys < (y0 + height)[..., None])  # (B, N, holes, H)
    in_x = (xs >= x0[..., None]) & (xs < (x0 + width)[..., None])  # (B, N, holes, W)
    holes = (in_y[..., :, None] & in_x[..., None, :]).any(2)  # (B, N, H, W)
    return series.masked_fill(holes[:, :, None], 0)
