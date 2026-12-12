"""hepsimlib.likelihood.coincidence: the Poisson-binomial distribution and k-of-n coincidences."""
from itertools import product

import numpy as np
import pytest

from hepsimlib.likelihood import coincidence as C

needs_scipy = pytest.mark.skipif(__import__("importlib").util.find_spec("scipy") is None,
                                 reason="the NumPy path needs SciPy")


def enumerate_dist(p):
    g, n = p.shape
    out = np.zeros((g, n + 1))
    for bits in product((0, 1), repeat=n):
        b = np.array(bits)
        out[:, b.sum()] += np.prod(np.where(b, p, 1 - p), axis=1)
    return out


@needs_scipy
def test_matches_enumeration():
    p = np.random.default_rng(0).random((5, 6))
    np.testing.assert_allclose(C.poisson_binomial(p), enumerate_dist(p), atol=1e-14)
    cum = C.p_at_least(p)
    np.testing.assert_allclose(cum[:, 0], 1.0, atol=1e-14)
    np.testing.assert_allclose(cum[:, -1], np.prod(p, 1), rtol=1e-12)
    k = np.array([0, 1, 3, 6, 2])
    want = [enumerate_dist(p)[i, k[i]:].sum() for i in range(5)]
    np.testing.assert_allclose(C.p_at_least_k(p, k), want, atol=1e-14)


@needs_scipy
def test_certain_and_impossible_elements():
    p = np.array([[1.0, 0.0, 1.0, 0.0]])
    assert C.p_at_least_k(p, [2])[0] == 1.0 and C.p_at_least_k(p, [3])[0] == 0.0


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_jax_matches_numpy(x64, dtype):
    import jax.numpy as jnp
    p = np.random.default_rng(1).random((7, 5)).astype(dtype)
    k = np.array([0, 1, 2, 3, 4, 5, 3])
    got = x64.jit(C.p_at_least_k)(jnp.asarray(p), jnp.asarray(k))
    assert got.dtype == dtype
    want = [enumerate_dist(p.astype(np.float64))[i, k[i]:].sum() for i in range(len(k))]
    np.testing.assert_allclose(np.asarray(got), want, atol=1e-6 if dtype == np.float32 else 1e-14)
    dist = C.poisson_binomial(jnp.asarray(p))
    np.testing.assert_allclose(np.asarray(dist.sum(1)), 1.0, atol=1e-6 if dtype == np.float32 else 1e-14)
