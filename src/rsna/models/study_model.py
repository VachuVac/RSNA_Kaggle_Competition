"""The Study model: Series of a Study in, one logit per Finding out.

A shared 2D Slice encoder sees each resampled Slice with its two neighbours as 3 channels
(2.5D); a 1-layer bi-GRU over the K Slice features and attention-MIL pooling turn a Series into
one token, to which a learned Series Descriptor type embedding is added; 12 learnable Finding
queries cross-attend over a Study's Series tokens (key padding mask) and give one logit each
(`docs/research/models.md` §8, docs/adr/0009). The encoder runs only on real Series, packed
across the batch, in chunks of a fixed number of images with the last chunk padded, so its batch
shape never changes: each new shape costs cuDNN ~24 s on an A5000 (note 006). The encoder is a
timm model whose pretrained weights are read from a local file (`fetch_weights` writes it once,
`configs/paths.yaml` `weights`), or `tiny`, a small stand-in for tests. Nothing here holds batch
statistics, so splitting a batch into micro-batches is the same update and padding images never
change a real one's features. Input preparation (uint8 -> float) is `rsna.train.inputs`'s.
"""

import os
from pathlib import Path

import timm
import torch
from safetensors.torch import save_file
from torch import nn

from rsna.data.dataset import SERIES_TYPES
from rsna.data.tables import FINDINGS

TINY_ENCODER = "tiny"
WEIGHTS_SUFFIX = ".safetensors"


class StudyModel(nn.Module):
    """Series `(B, N, K, H, W)` float, types `(B, N)` int64, mask `(B, N)` bool -> logits `(B, 12)`.

    `mask` is True for a real Series; padding Series are never encoded and never attended to,
    so they do not change the logits. Every Study needs at least one real Series. The encoder
    sees `encoder_chunk` images per call, the last call zero-padded (`None`: all at once).
    """

    def __init__(
        self,
        encoder: nn.Module,
        n_features: int,
        gru_hidden: int,
        attention_hidden: int,
        encoder_chunk: int | None,
    ) -> None:
        super().__init__()
        token = 2 * gru_hidden
        self.encoder = encoder
        self.encoder_chunk = encoder_chunk
        self.gru = nn.GRU(n_features, gru_hidden, batch_first=True, bidirectional=True)
        self.slice_attention = nn.Sequential(
            nn.Linear(token, attention_hidden), nn.Tanh(), nn.Linear(attention_hidden, 1)
        )
        self.type_embedding = nn.Embedding(SERIES_TYPES, token)
        self.queries = nn.Parameter(torch.randn(len(FINDINGS), token) * token**-0.5)
        self.cross_attention = nn.MultiheadAttention(token, num_heads=1, batch_first=True)
        self.finding_weight = nn.Parameter(torch.zeros(len(FINDINGS), token))
        self.finding_bias = nn.Parameter(torch.zeros(len(FINDINGS)))

    def forward(self, series: torch.Tensor, series_type: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Logits `(B, 12)` in `FINDINGS` order; shapes as in the class docstring."""
        b, n, k = series.shape[:3]
        real = series[mask]  # (M, K, H, W), M real Series in the batch
        features = self._encode(neighbour_channels(real).flatten(0, 1))  # (M * K, F)
        hidden, _ = self.gru(features.unflatten(0, (real.shape[0], k)))  # (M, K, 2G)
        attention = torch.softmax(self.slice_attention(hidden), dim=1)  # (M, K, 1)
        pooled = (attention * hidden).sum(dim=1)  # (M, 2G)
        tokens = pooled.new_zeros((b, n, pooled.shape[-1]))  # (B, N, 2G)
        tokens[mask] = pooled
        tokens = tokens + self.type_embedding(series_type)
        queries = self.queries.unsqueeze(0).expand(b, -1, -1)  # (B, 12, 2G)
        attended, _ = self.cross_attention(
            queries, tokens, tokens, key_padding_mask=~mask, need_weights=False
        )  # (B, 12, 2G)
        return (attended * self.finding_weight).sum(dim=-1) + self.finding_bias

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        # (I, 3, H, W) -> (I, F), in `encoder_chunk`-image calls with the last one zero-padded. No
        # layer mixes images (no batch statistics), so the padding never changes a real feature.
        if self.encoder_chunk is None:
            return self.encoder(images)
        n, chunk = images.shape[0], self.encoder_chunk
        padding = images.new_zeros((-n % chunk, *images.shape[1:]))
        chunks = torch.cat([images, padding]).split(chunk)
        return torch.cat([self.encoder(part) for part in chunks])[:n]


def neighbour_channels(series: torch.Tensor) -> torch.Tensor:
    """2.5D channels: `(M, K, H, W)` -> `(M, K, 3, H, W)`, Slice j as (j - 1, j, j + 1).

    Neighbours are taken in the resampled stack; the first and last Slices repeat themselves
    where a neighbour is missing.
    """
    k = series.shape[1]
    index = torch.arange(k, device=series.device)
    previous = index.sub(1).clamp(min=0)
    following = index.add(1).clamp(max=k - 1)
    return torch.stack([series[:, previous], series, series[:, following]], dim=2)


def build_model(model_cfg: dict, weights_dir: Path | None) -> StudyModel:
    """The Study model of the `model` section of an experiment config, on the CPU.

    Keys: `encoder` (a timm model name or `tiny`), `pretrained` (load the encoder's weights from
    `weights_file(weights_dir, encoder)`), `drop_path_rate`, `grad_checkpointing`, `gru_hidden`
    (per direction), `attention_hidden`, `encoder_chunk` (images per encoder call; `None`: all
    at once).

    Raises:
        FileNotFoundError: `pretrained` is set and the weights file is absent; run
            `scripts/fetch_weights.py`.
    """
    name = model_cfg["encoder"]
    if name == TINY_ENCODER:
        encoder, n_features = _tiny_encoder(), _TINY_FEATURES
    else:
        encoder = _timm_encoder(name, model_cfg, weights_dir)
        n_features = encoder.num_features
        encoder.set_grad_checkpointing(bool(model_cfg["grad_checkpointing"]))
    return StudyModel(
        encoder,
        n_features,
        model_cfg["gru_hidden"],
        model_cfg["attention_hidden"],
        model_cfg["encoder_chunk"],
    )


def weights_file(weights_dir: Path, encoder: str) -> Path:
    """Where the pretrained weights of the timm model `encoder` are kept under `weights_dir`."""
    return weights_dir / f"{encoder}{WEIGHTS_SUFFIX}"


def fetch_weights(encoder: str, weights_dir: Path) -> Path:
    """Download the pretrained weights of the timm model `encoder` once; returns their file.

    Needs the internet (Hugging Face Hub); an existing file is kept. Written under a
    temporary name and renamed.
    """
    path = weights_file(weights_dir, encoder)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    state = timm.create_model(encoder, pretrained=True).state_dict()
    tmp = path.with_name(path.name + ".tmp")
    save_file({k: v.contiguous() for k, v in state.items()}, str(tmp))
    os.replace(tmp, path)
    return path


_TINY_FEATURES = 16


def _tiny_encoder() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, _TINY_FEATURES, kernel_size=4, stride=4),
        nn.GELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def _timm_encoder(name: str, model_cfg: dict, weights_dir: Path | None) -> nn.Module:
    overlay = None
    if model_cfg["pretrained"]:
        path = weights_file(weights_dir, name) if weights_dir is not None else None
        if path is None or not path.is_file():
            raise FileNotFoundError(
                f"no pretrained weights for {name} at {path}; run scripts/fetch_weights.py --encoder {name}"
            )
        overlay = {"file": str(path)}
    return timm.create_model(
        name,
        pretrained=bool(model_cfg["pretrained"]),
        pretrained_cfg_overlay=overlay,
        num_classes=0,
        in_chans=3,
        drop_path_rate=model_cfg["drop_path_rate"],
    )
