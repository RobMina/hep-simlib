"""hepsimlib.likelihood.censored.censored_charge_nll: charge-only seen/silent likelihood with a background admixture.

Checks: the closed form without background (Gaussian density / normal CDF), normalisation of the full observation
model (silent probability + the seen density integrated over the selected charges = 1), JAX = NumPy in float64,
float32 close, and finite JAX gradients that match central differences, including a channel the signal cannot reach.
"""
import numpy as np
import pytest

from hepsimlib.likelihood import censored_charge_nll

pytest.importorskip("scipy")
from scipy import integrate, stats  # noqa: E402

CASES = [  # mu_logq, log_sigma_q, log_threshold, p_bkg, bkg_mu, bkg_log_sigma
    (np.log(20.0), np.log(0.4), np.log(4.5), 0.0, 0.0, 0.0),
    (np.log(3.0), np.log(0.6), np.log(4.5), 0.02, np.log(2.0), np.log(0.5)),
    (np.log(0.05), np.log(0.8), np.log(4.5), 0.01, np.log(2.0), np.log(0.5)),
    (np.log(40.0), np.log(0.3), np.log(4.5), 0.2, np.log(6.0), np.log(0.3)),
]


def test_without_background_it_is_the_censored_log_normal():
    mq, lsq, lthr = np.log(8.0), np.log(0.5), np.log(4.5)
    lq = np.log(np.array([5.0, 9.0, 30.0]))
    seen = censored_charge_nll(mq, lsq, lthr, np.ones(3, bool), lq)
    np.testing.assert_allclose(seen, -stats.norm.logpdf(lq, mq, np.exp(lsq)), rtol=1e-13)
    silent = censored_charge_nll(mq, lsq, lthr, False)
    np.testing.assert_allclose(silent, -stats.norm.logcdf((lthr - mq) / np.exp(lsq)), rtol=1e-13)


@pytest.mark.parametrize("case", range(len(CASES)))
def test_the_observation_model_is_normalised(case):
    mq, lsq, lthr, pb, mb, lsb = CASES[case]
    p_silent = np.exp(-censored_charge_nll(mq, lsq, lthr, False, p_bkg=pb, bkg_mu_logq=mb, bkg_log_sigma_q=lsb))
    # a seen channel's log charge lies above the threshold; the signal's density there integrates to P(seen)
    p_seen_sig = stats.norm.sf((lthr - mq) / np.exp(lsq))

    def dens(x):
        return np.exp(-censored_charge_nll(mq, lsq, lthr, True, x, p_bkg=pb, bkg_mu_logq=mb, bkg_log_sigma_q=lsb))

    p_seen, _ = integrate.quad(dens, lthr, lthr + 40, limit=400, epsabs=1e-14, epsrel=1e-12)
    np.testing.assert_allclose(p_silent + p_seen, 1.0, atol=1e-10)
    if pb > 0:
        assert p_seen > p_seen_sig


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_jax_equals_numpy_and_gradients_are_finite(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        args = np.array(CASES, np.float64)
        lq = np.log(np.array([5.0, 6.0, 7.0, 50.0]))
        for seen in (True, False):
            ref = censored_charge_nll(*args[:, :3].T, seen, lq, p_bkg=args[:, 3], bkg_mu_logq=args[:, 4],
                                      bkg_log_sigma_q=args[:, 5])
            x = jnp.asarray(args, dtype)

            def f(x, seen=seen):
                return censored_charge_nll(x[:, 0], x[:, 1], x[:, 2], seen, jnp.asarray(lq, dtype), p_bkg=x[:, 3],
                                           bkg_mu_logq=x[:, 4], bkg_log_sigma_q=x[:, 5])

            got = np.asarray(f(x), np.float64)
            np.testing.assert_allclose(got, ref, rtol=1e-12 if dtype == "float64" else 2e-5, atol=1e-12)
            g = np.asarray(jax.jacfwd(lambda x: jnp.sum(f(x)))(x), np.float64)
            assert np.all(np.isfinite(g))
            if dtype == "float64":
                h = 1e-6
                for i in range(args.shape[0]):
                    for j in range(args.shape[1]):
                        e = np.zeros_like(args)
                        e[i, j] = h
                        if j == 3 and args[i, 3] == 0:
                            # p_bkg = 0 is the edge of its range: a forward difference (the NLL is smooth there)
                            fd = (np.sum(f(jnp.asarray(args + e))) - np.sum(f(jnp.asarray(args)))) / h
                            np.testing.assert_allclose(g[i, j], float(fd), rtol=1e-4, atol=1e-6)
                            continue
                        fd = (np.sum(f(jnp.asarray(args + e))) - np.sum(f(jnp.asarray(args - e)))) / (2 * h)
                        np.testing.assert_allclose(g[i, j], float(fd), rtol=1e-6, atol=1e-8)
    finally:
        jax.config.update("jax_enable_x64", prev)


@pytest.mark.parametrize("w", [0.1, 0.4])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_the_soft_threshold_model_is_normalised(case, w):
    """With a turn-on of width w the seen density (now also below the threshold) and the silent probability sum to 1."""
    mq, lsq, lthr, pb, mb, lsb = CASES[case]
    kw = dict(p_bkg=pb, bkg_mu_logq=mb, bkg_log_sigma_q=lsb, threshold_width=w)
    p_silent = np.exp(-censored_charge_nll(mq, lsq, lthr, False, **kw))

    def dens(x):
        return np.exp(-censored_charge_nll(mq, lsq, lthr, True, x, **kw))

    lo, hi = lthr - 12 * w, lthr + 40
    pts = [x for x in (lthr, mq, mb) if lo < x < hi]
    p_seen, _ = integrate.quad(dens, lo, hi, points=pts, limit=400, epsabs=1e-14, epsrel=1e-12)
    np.testing.assert_allclose(p_silent + p_seen, 1.0, atol=1e-9)


def test_a_vanishing_width_is_the_hard_cut():
    mq, lsq, lthr, pb, mb, lsb = CASES[1]
    kw = dict(p_bkg=pb, bkg_mu_logq=mb, bkg_log_sigma_q=lsb)
    lq = lthr + np.array([0.05, 0.3, 2.0])
    hard = censored_charge_nll(mq, lsq, lthr, np.ones(3, bool), lq, **kw)
    soft = censored_charge_nll(mq, lsq, lthr, np.ones(3, bool), lq, threshold_width=1e-6, **kw)
    np.testing.assert_allclose(soft, hard, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(censored_charge_nll(mq, lsq, lthr, False, threshold_width=1e-6, **kw),
                               censored_charge_nll(mq, lsq, lthr, False, **kw), rtol=1e-9)


def test_a_floated_threshold_has_an_interior_optimum_with_a_soft_turn_on():
    """Channels drawn from the soft-threshold model: the summed NLL as a function of the threshold has its minimum
    inside the scanned range, near the true threshold (under the hard cut it would fall all the way up to the smallest
    seen charge)."""
    rng = np.random.default_rng(11)
    n, lthr, w, sq = 20000, np.log(4.5), 0.2, 0.35
    mq = rng.uniform(np.log(1.5), np.log(20.0), n)
    x = rng.normal(mq, sq)
    seen = rng.uniform(size=n) < stats.norm.cdf((x - lthr) / w)
    grid = lthr + np.linspace(-0.3, 0.3, 61)
    nll = [np.sum(censored_charge_nll(mq, np.log(sq), g, seen, x, threshold_width=w)) for g in grid]
    k = int(np.argmin(nll))
    assert 0 < k < len(grid) - 1
    assert abs(grid[k] - lthr) < 0.03


def test_soft_threshold_gradients_match_central_differences():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        args = np.array([c + (0.25,) for c in CASES], np.float64)
        args[0, 3] = 0.0
        lq = np.log(np.array([4.0, 5.0, 3.0, 50.0]))
        for seen in (True, False):
            def f(x, seen=seen):
                return censored_charge_nll(x[:, 0], x[:, 1], x[:, 2], seen, jnp.asarray(lq), p_bkg=x[:, 3],
                                           bkg_mu_logq=x[:, 4], bkg_log_sigma_q=x[:, 5], threshold_width=x[:, 6])

            ref = censored_charge_nll(*args[:, :3].T, seen, lq, p_bkg=args[:, 3], bkg_mu_logq=args[:, 4],
                                      bkg_log_sigma_q=args[:, 5], threshold_width=args[:, 6])
            np.testing.assert_allclose(np.asarray(f(jnp.asarray(args))), ref, rtol=1e-12, atol=1e-12)
            g = np.asarray(jax.jacfwd(lambda x: jnp.sum(f(x)))(jnp.asarray(args)))
            assert np.all(np.isfinite(g))
            h = 1e-6
            for i in range(args.shape[0]):
                for j in range(args.shape[1]):
                    if j == 3 and args[i, 3] == 0:
                        continue          # the p_bkg = 0 edge is covered by the forward difference above
                    e = np.zeros_like(args)
                    e[i, j] = h
                    fd = (np.sum(f(jnp.asarray(args + e))) - np.sum(f(jnp.asarray(args - e)))) / (2 * h)
                    np.testing.assert_allclose(g[i, j], float(fd), rtol=1e-6, atol=1e-8)
    finally:
        jax.config.update("jax_enable_x64", prev)
