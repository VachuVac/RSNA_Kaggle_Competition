import numpy as np
import pytest

from rsna.data.tables import FINDINGS
from rsna.train.proxies import apply_proxies, finding_proxies

SYNOVITIS, EFFUSION = FINDINGS.index("Synovitis"), FINDINGS.index("Effusion")


def config(proxies):
    return {"predict": {"proxies": proxies}}


def test_a_proxied_finding_takes_its_proxys_probability():
    probs = np.array([[0.1 * j for j in range(12)], [0.05 * j for j in range(12)]], np.float32)

    proxied = apply_proxies(probs, {"Synovitis": "Effusion"})

    assert proxied[:, SYNOVITIS].tolist() == pytest.approx([0.7, 0.35])
    assert proxied[:, EFFUSION].tolist() == pytest.approx([0.7, 0.35])
    others = [j for j in range(12) if j != SYNOVITIS]
    np.testing.assert_array_equal(proxied[:, others], probs[:, others])


def test_applying_proxies_leaves_the_input_unchanged():
    probs = np.zeros((1, 12))
    probs[0, EFFUSION] = 0.9

    apply_proxies(probs, {"Synovitis": "Effusion"})

    assert probs[0, SYNOVITIS] == 0.0


def test_a_single_studys_probabilities_can_be_proxied():
    probs = np.arange(12, dtype=np.float64)

    assert apply_proxies(probs, {"Synovitis": "Effusion"})[SYNOVITIS] == EFFUSION


def test_no_proxies_by_default():
    assert finding_proxies(config(None)) == {}


def test_a_run_directory_config_from_before_proxies_has_none():
    assert finding_proxies({"data": {}}) == {}


def test_the_configured_proxies_are_read():
    assert finding_proxies(config({"Synovitis": "Effusion"})) == {"Synovitis": "Effusion"}


@pytest.mark.parametrize(
    "proxies, named",
    [
        ({"Synovitis": "Effusions"}, "Effusions"),
        ({"Synovits": "Effusion"}, "Synovits"),
        ({"Synovitis": "Synovitis"}, "Synovitis"),
        ({"Synovitis": "Effusion", "Effusion": "Baker's"}, "Effusion"),
    ],
)
def test_a_proxy_that_is_not_another_unproxied_finding_is_refused(proxies, named):
    with pytest.raises(ValueError, match=named):
        finding_proxies(config(proxies))
