import pytest
import torch

from rsna.models.study_model import build_model, neighbour_channels

TINY = {
    "encoder": "tiny",
    "pretrained": False,
    "drop_path_rate": 0.0,
    "grad_checkpointing": False,
    "gru_hidden": 8,
    "attention_hidden": 4,
    "encoder_chunk": None,
}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model(TINY, weights_dir=None).eval()


def test_neighbour_channels_hold_the_previous_own_and_next_slice_with_edges_replicated():
    series = torch.arange(4, dtype=torch.float32)[None, :, None, None].expand(1, 4, 2, 2)  # (M, K, H, W)

    channels = neighbour_channels(series)

    assert tuple(channels.shape) == (1, 4, 3, 2, 2)
    assert channels[0, :, :, 0, 0].tolist() == [[0, 0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 3]]


def test_a_study_batch_gives_twelve_logits_per_study(model):
    series = torch.rand(2, 3, 24, 16, 16)
    types = torch.tensor([[0, 2, 4], [1, 3, 0]])
    mask = torch.tensor([[True, True, True], [True, True, False]])

    assert tuple(model(series, types, mask).shape) == (2, 12)


def test_padding_series_do_not_change_the_logits(model):
    series = torch.rand(1, 2, 24, 16, 16)
    types = torch.tensor([[0, 3]])
    alone = model(series, types, torch.tensor([[True, True]]))

    padded_series = torch.cat([series, torch.full((1, 1, 24, 16, 16), float("nan"))], dim=1)
    padded = model(padded_series, torch.tensor([[0, 3, 5]]), torch.tensor([[True, True, False]]))

    torch.testing.assert_close(padded, alone)


def test_encoder_chunks_do_not_change_the_logits(model):
    series = torch.rand(2, 3, 24, 16, 16)
    types = torch.tensor([[0, 2, 4], [1, 3, 0]])
    mask = torch.tensor([[True, True, True], [True, True, False]])
    whole = model(series, types, mask)

    torch.manual_seed(0)
    chunked = build_model(TINY | {"encoder_chunk": 32}, weights_dir=None).eval()

    torch.testing.assert_close(chunked(series, types, mask), whole)


def test_the_encoder_sees_one_batch_size_whatever_the_series_count():
    model = build_model(TINY | {"encoder_chunk": 32}, weights_dir=None)
    seen = set()
    model.encoder.register_forward_hook(lambda module, args, output: seen.add(args[0].shape[0]))

    for n in (1, 2, 5):
        types, mask = torch.zeros(1, n, dtype=torch.long), torch.ones(1, n, dtype=torch.bool)
        model(torch.rand(1, n, 24, 16, 16), types, mask)

    assert seen == {32}
