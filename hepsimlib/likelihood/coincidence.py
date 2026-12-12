"""k-of-n coincidences of independent detections: the Poisson-binomial distribution.

A coincidence that needs at least k of n independent elements (layers, planes, stations) to fire, each with its own
probability p_j, fires with

    P(at least k of n) = sum_{m >= k} P(m),   P = the Poisson-binomial distribution of p_1, ..., p_n,

built here by the exact recurrence over the elements (no normal or Poisson approximation), one row per group:

    dist_0 = (1, 0, ..., 0);   dist_j[m] = dist_{j-1}[m] (1 - p_j) + dist_{j-1}[m - 1] p_j.

The per-element probabilities come from the caller, for example ``p_detect`` of :mod:`.detection` at a threshold,
combined over the readout ends of an element. NumPy (float64) or JAX (the input dtype), inferred from the inputs;
n is a static shape.
"""
import numpy as np

from ._special import backend, floating


def poisson_binomial(p):
    """dist [g, n + 1]: the probability of exactly m of the n elements firing, from p [g, n] (independent)."""
    b = backend(p)
    (p,) = floating(b, p)
    xp = b.xp
    g, n = p.shape
    if not b.jax:
        dist = np.zeros((g, n + 1))
        dist[:, 0] = 1.0
        for j in range(n):
            q = p[:, j:j + 1]
            dist[:, 1:] = dist[:, 1:] * (1 - q) + dist[:, :-1] * q
            dist[:, 0] *= (1 - q[:, 0])
        return dist
    dist = xp.zeros((g, n + 1), p.dtype).at[:, 0].set(1.0)
    for j in range(n):
        q = p[:, j:j + 1]
        tail = dist[:, 1:] * (1 - q) + dist[:, :-1] * q
        dist = dist.at[:, 1:].set(tail).at[:, 0].multiply(1 - q[:, 0])
    return dist


def p_at_least(p):
    """[g, n + 1]: P(at least m of n fire) for m = 0..n (column 0 is 1 up to rounding), from p [g, n]."""
    b = backend(p)
    xp = b.xp
    dist = poisson_binomial(p)
    return xp.cumsum(dist[:, ::-1], axis=1)[:, ::-1]


def p_at_least_k(p, k):
    """[g]: P(at least k_i of the n elements of group i fire), p [g, n], k [g] integers in 0..n (outside that range
    NumPy raises and JAX clamps, as their indexing does)."""
    b = backend(p, k)
    xp = b.xp
    cum = p_at_least(xp.asarray(p))
    if b.jax:
        return cum[xp.arange(cum.shape[0]), xp.asarray(k).astype(int)]
    return cum[np.arange(cum.shape[0]), np.asarray(k, np.int64)]


__all__ = ["poisson_binomial", "p_at_least", "p_at_least_k"]
