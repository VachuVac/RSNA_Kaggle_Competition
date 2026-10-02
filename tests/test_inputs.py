import pytest
import torch

from rsna.train.inputs import to_model_input


def test_uint8_becomes_float_scaled_to_unit_range_then_standardised():
    series = torch.tensor([0, 255], dtype=torch.uint8).reshape(1, 1, 2, 1, 1)

    out = to_model_input(series)

    assert out.dtype == torch.float32
    assert out.flatten().tolist() == pytest.approx([-0.449 / 0.226, 0.551 / 0.226])
