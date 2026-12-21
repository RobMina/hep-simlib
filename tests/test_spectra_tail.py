"""Delayed-charge tail of the dark-pulse charge spectrum (spe_spectrum p_delayed / tail_scale): identical to the
tail-free model at p_delayed = 0, mass conserved, the exGaussian CDF against a numerical convolution, the binned
expectation against a Monte Carlo of the generative model, and the JAX twin (values and gradients) in float64 and
float32."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy import integrate, stats  # noqa: E402

from hepsimlib import likelihood as L  # noqa: E402
from hepsimlib.likelihood._special import backend  # noqa: E402
from hepsimlib.likelihood.spectra import _exgauss_cdf  # noqa: E402

EDGES = np.linspace(-1.0, 15.0, 641)
P = dict(n_pulses=1e5, gain=1.0, pedestal=0.05, sigma0=0.08, sigma1=0.05, lam=0.15)


def test_tail_off_equals_the_tail_free_model():
    ref = L.spe_spectrum(EDGES, **P)
    np.testing.assert_allclose(L.spe_spectrum(EDGES, **P, p_delayed=0.0, tail_scale=0.3), ref, rtol=1e-12,
                               atol=1e-12 * ref.max())
    with pytest.raises(ValueError):
        L.spe_spectrum(EDGES, **P, p_delayed=0.1)
    with pytest.raises(ValueError):
        L.spe_spectrum(EDGES, **P, tail_scale=0.3)
    for bad in (dict(p_delayed=1.2, tail_scale=0.3), dict(p_delayed=-0.1, tail_scale=0.3),
                dict(p_delayed=0.1, tail_scale=-0.3)):
        with pytest.raises(ValueError):
            L.spe_spectrum(EDGES, **P, **bad)


@pytest.mark.parametrize("tail_scale", [0.0, 1e-9, 1e-4])
def test_vanishing_tail_scale_is_the_tail_free_shape(tail_scale):
    ref = L.spe_spectrum(EDGES, **P)
    mu = L.spe_spectrum(EDGES, **P, p_delayed=0.3, tail_scale=tail_scale)
    assert np.all(np.isfinite(mu))
    np.testing.assert_allclose(mu, ref, rtol=0, atol=2 * tail_scale * ref.max() / 0.025 + 1e-9 * ref.max())


def test_broadcast_over_tail_parameters():
    pd, ts = np.array([0.0, 0.1, 0.3]), np.array([0.2, 0.3, 0.5])
    mu = L.spe_spectrum(EDGES, **P, p_delayed=pd, tail_scale=ts)
    assert mu.shape == (3, len(EDGES) - 1)
    for k in range(3):
        np.testing.assert_allclose(mu[k], L.spe_spectrum(EDGES, **P, p_delayed=pd[k], tail_scale=ts[k]), rtol=1e-12)


@pytest.mark.parametrize("tail_scale", [0.03, 0.3, 3.0])
def test_tail_conserves_mass_and_moves_charge_up(tail_scale):
    ref = L.spe_spectrum(EDGES, **P)
    mu = L.spe_spectrum(EDGES, **P, p_delayed=0.2, tail_scale=tail_scale)
    assert abs(mu.sum() - ref.sum()) < 1e-8 * ref.sum()
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    # mean charge rises by p_delayed * E[u] * gain, E[u] of the exponential truncated to (0, 1)
    eu = tail_scale - np.exp(-1 / tail_scale) / -np.expm1(-1 / tail_scale)
    assert abs((c * mu).sum() / mu.sum() - (c * ref).sum() / ref.sum() - 0.2 * eu) < 2e-4


@pytest.mark.parametrize("sd,scale", [(0.1, 0.05), (0.1, 1.0), (0.02, 0.5), (0.1, 0.004), (0.1, 0.001)])
def test_exgauss_cdf_matches_numerical_convolution(sd, scale):
    x = np.linspace(-1.0, 3.0, 41)
    got = _exgauss_cdf(backend(x), x, 0.0, sd, scale)
    ref = [integrate.quad(lambda u: stats.expon.pdf(u, scale=scale) * stats.norm.cdf(xi - u, scale=sd), 0, np.inf,
                          limit=200, epsabs=1e-13)[0] for xi in x]
    np.testing.assert_allclose(got, ref, atol=1e-9)
    # far left of the peak: no overflow, no negative CDF
    far = _exgauss_cdf(backend(x), np.array([-40.0, -5.0]), 0.0, sd, scale)
    assert np.all(np.isfinite(far)) and np.all(far >= -1e-300)


def test_binned_expectation_matches_monte_carlo():
    rng = np.random.default_rng(5)
    n, p_d, eta = 400_000, 0.25, 0.35
    lam, gain, ped, s0, s1 = 0.15, 1.0, 0.05, 0.08, 0.05
    # Borel cell counts by the branching chain: each generation is Poisson(lam * size of the previous one)
    cells, gen = np.ones(n, int), np.ones(n, int)
    while gen.any():
        gen = rng.poisson(lam * gen)
        cells += gen
    u = -eta * np.log1p(-rng.random(n) * -np.expm1(-1 / eta))       # exponential(eta) truncated to (0, 1)
    q = ped + gain * cells + np.where(rng.random(n) < p_d, u * gain, 0.0) \
        + rng.normal(0, 1, n) * np.sqrt(s0 ** 2 + cells * s1 ** 2)
    edges = np.linspace(0.4, 6.0, 113)
    obs = np.histogram(q, edges)[0]
    mu = L.spe_spectrum(edges, n, gain, ped, s0, s1, lam, n_max=20, p_delayed=p_d, tail_scale=eta)
    m = mu > 20
    chi2 = (((obs - mu) ** 2) / mu)[m].sum()
    assert chi2 / m.sum() < 1.3, chi2 / m.sum()
    # the tail-free model is excluded by the same data
    mu0 = L.spe_spectrum(edges, n, gain, ped, s0, s1, lam, n_max=20)
    assert ((((obs - mu0) ** 2) / np.maximum(mu0, 1))[m].sum()) / m.sum() > 10


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_tail_jax_twin_and_gradients(dtype, x64):
    import jax
    import jax.numpy as jnp
    from hepsimlib.testing.gradcheck import check_gradient
    e = np.linspace(0.35, 6.0, 114)
    p0 = np.array([1.0, 0.02, 0.12, 0.08, 0.15, 0.2, 0.3])           # gain, ped, s0, s1, lam, p_delayed, tail_scale
    w = np.linspace(0.5, 1.5, 113)

    def spe(p, xe):
        return L.spe_spectrum(xe, 3e4, p[0], p[1], p[2], p[3], p[4], p_delayed=p[5], tail_scale=p[6])

    ref = spe(p0, e)
    pj = jnp.asarray(p0, dtype)
    js = spe(pj, jnp.asarray(e, dtype))
    assert js.dtype == dtype
    tol = 1e-10 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(np.asarray(js), ref, rtol=tol, atol=tol * ref.max())

    def f(p):
        return jnp.sum(w * jnp.log(spe(p, jnp.asarray(e, p.dtype))))

    check_gradient(f, p0, dtype=dtype).assert_ok()
    assert np.all(np.isfinite(np.asarray(jax.grad(f)(pj))))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("scale", [0.0, 1e-6, 1e-3, 0.01, 0.3])
def test_exgauss_jax_matches_numpy_across_the_switch(dtype, scale, x64):
    import jax.numpy as jnp
    x = np.linspace(-6.0, 8.0, 281)
    ref = _exgauss_cdf(backend(x), x, 0.0, 1.0, scale)
    xj = jnp.asarray(x, dtype)
    got = _exgauss_cdf(backend(xj), xj, jnp.asarray(0.0, dtype), jnp.asarray(1.0, dtype), jnp.asarray(scale, dtype))
    assert got.dtype == dtype and np.all(np.isfinite(np.asarray(got)))
    np.testing.assert_allclose(np.asarray(got), ref, atol=1e-12 if dtype == "float64" else 3e-6)
    assert np.all(np.asarray(got) >= -3e-7)                 # far left: no negative CDF beyond rounding


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("p_d,ts", [(0.0, 0.3), (0.2, 1e-3), (0.2, 0.0)])
def test_tail_gradients_at_the_boundaries(dtype, p_d, ts, x64):
    import jax
    import jax.numpy as jnp
    e = np.linspace(0.35, 6.0, 114)
    w = np.linspace(0.5, 1.5, 113)

    def f(p):
        mu = L.spe_spectrum(jnp.asarray(e, p.dtype), 3e4, p[0], p[1], p[2], p[3], p[4], p_delayed=p[5],
                            tail_scale=p[6])
        return jnp.sum(w * jnp.log(mu))

    p0 = jnp.asarray([1.0, 0.02, 0.12, 0.08, 0.15, p_d, ts], dtype)
    g = np.asarray(jax.grad(f)(p0))
    assert np.all(np.isfinite(g)), g
    g64 = np.asarray(jax.grad(f)(jnp.asarray(p0, jnp.float64)))
    np.testing.assert_allclose(g, g64, rtol=2e-3, atol=2e-3 * np.abs(g64).max())   # the dtype changes rounding only
    if ts >= 0.1:                                           # central differences need room on both sides
        from hepsimlib.testing.gradcheck import check_gradient
        # in float64: a float32 central difference of this sum is rounding-limited at p_d = 0 (~1% at the JAX floor)
        check_gradient(f, np.asarray(p0, np.float64), dtype="float64").assert_ok()   # linear in p_d: exact at 0


def test_mixed_dtypes_keep_the_float32_contract(x64):
    import jax.numpy as jnp
    p = jnp.asarray([1.0, 0.02, 0.12, 0.08, 0.15, 0.2], jnp.float32)
    mu = L.spe_spectrum(jnp.asarray(EDGES, jnp.float32), 3e4, p[0], p[1], p[2], p[3], p[4], p_delayed=p[5],
                        tail_scale=0.3)                     # a Python float with x64 on
    assert mu.dtype == jnp.float32
