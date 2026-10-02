import math

import pytest
import torch

from rsna.train.loss import weighted_bce


def test_weighted_bce_is_the_weighted_sum_over_the_weight_sum():
    logits = torch.zeros(1, 3)
    values = torch.tensor([[1.0, 0.0, 0.3]])
    weights = torch.tensor([[1.0, 0.0, 2.0]])

    assert weighted_bce(logits, values, weights).item() == pytest.approx(math.log(2))


def test_weighted_bce_takes_the_normaliser_of_the_whole_batch():
    logits = torch.zeros(1, 2)
    weights = torch.ones(1, 2)

    loss = weighted_bce(logits, torch.ones(1, 2), weights, weight_sum=torch.tensor(4.0))

    assert loss.item() == pytest.approx(2 * math.log(2) / 4)


def test_weight_zero_targets_give_no_gradient():
    logits = torch.tensor([[2.0, -1.0, 0.5]], requires_grad=True)
    values = torch.tensor([[0.0, 1.0, 1.0]])
    weights = torch.tensor([[1.0, 0.0, 1.0]])

    weighted_bce(logits, values, weights).backward()

    assert logits.grad[0, 1].item() == 0
    assert logits.grad[0, 0].item() != 0
