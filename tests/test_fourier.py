import numpy as np
import pytest

from synturb.fourier import forward_dft, inverse_dft

SEED = 12345


def test_inverse_dft():
    """Inversing the DFT gives the original field."""
    rng = np.random.default_rng(SEED)
    u = rng.standard_normal((4, 8, 8))
    assert np.allclose(inverse_dft(forward_dft(u, 1, 2), 1, 2), u)


def test_parseval():
    """Parseval's theorem is statisfied."""
    rng = np.random.default_rng(SEED)
    n, dx = 32, 0.05
    u = rng.standard_normal((n, n))
    u_hat = forward_dft(u, dx, 2)
    assert np.sum(np.abs(u_hat) ** 2) / (n * dx) ** 4 == pytest.approx(
        np.mean(u**2))
