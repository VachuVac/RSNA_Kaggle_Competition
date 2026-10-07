"""Finding proxies: a Finding predicted with another Finding's probability.

Owns the experiment-config setting `predict.proxies` (`{Finding: proxy Finding}`, `null` for none)
and its one application. A Finding whose head learns nothing (Synovitis has weight 0 on every
Study `derived-v0` trains on, note 009) predicts a constant 0.5; a correlated Finding's
probability ranks Studies better. The setting is read wherever predictions are scored or written:
the external check of the run report (`rsna.train.run`) and the fold ensemble of the Submission
(`rsna.infer.ensemble`, through the checkpoints bundle's marker), so the two never disagree.
Training, fold validation and the prediction files a run writes are the model's own. Torch-free.
"""

import numpy as np

from rsna.data.tables import FINDINGS


def finding_proxies(cfg: dict) -> dict[str, str]:
    """`{Finding: proxy Finding}` from the merged config `cfg`; `{}` when unset or absent.

    A run directory's `config.yaml` written before the setting existed has no `predict` section
    and reads as `{}`.

    Raises:
        ValueError: a key or value is not a Finding, a Finding is its own proxy, or a proxy is
            itself proxied.
    """
    proxies = dict(cfg.get("predict", {}).get("proxies") or {})
    for finding, proxy in proxies.items():
        if finding not in FINDINGS or proxy not in FINDINGS:
            raise ValueError(f"predict.proxies {finding}: {proxy} names something other than a Finding")
        if proxy == finding or proxy in proxies:
            raise ValueError(f"predict.proxies: {finding}'s proxy {proxy} must be another, unproxied Finding")
    return proxies


def apply_proxies(probs: np.ndarray, proxies: dict[str, str]) -> np.ndarray:
    """`probs` (`(..., 12)`, `FINDINGS` order) with proxied Findings' probabilities replaced.

    Returns a copy in which each Finding of `proxies` (`finding_proxies`) holds its proxy's
    probability; `probs` is unchanged.
    """
    proxied = probs.copy()
    for finding, proxy in proxies.items():
        proxied[..., FINDINGS.index(finding)] = probs[..., FINDINGS.index(proxy)]
    return proxied
