"""hepsimlib.likelihood.detection, continuous part: the continuous-threshold detection probability (regularized
incomplete gamma, exact derivatives in mu and the threshold), the pulse-efficiency turn-on (threshold jitter and
plateau), the Borel dark-pulse tail at a continuous threshold and the background remainder censored at zero.
NumPy (float64) and JAX (float32 and float64)."""
import numpy as np
import pytest

scipy = pytest.importorskip("scipy")
from scipy import integrate, optimize, special, stats  # noqa: E402

from hepsimlib import likelihood as L  # noqa: E402
from hepsimlib import testing as T  # noqa: E402
from hepsimlib.likelihood import detection as D  # noqa: E402

MUS = np.geomspace(1e-4, 1e3, 71)
THRESHOLDS = [0.5, 0.9, 1.0, 1.7, 3.0, 5.5, 12.25, 40.0, 150.0, 300.0]


# ------------------------------------------------------------------------------------------------ continuous
@pytest.mark.parametrize("a", THRESHOLDS)
def test_continuous_matches_the_incomplete_gamma(a):
    lp = L.log_p_detect_continuous(MUS, a)
    lq = L.log_p_miss_continuous(MUS, a)
    with np.errstate(divide="ignore"):
        ref_p = np.log(special.gammainc(a, MUS))
        ref_q = np.log(special.gammaincc(a, MUS))
    ok = np.isfinite(ref_p) & (ref_p > -600)
    np.testing.assert_allclose(lp[ok], ref_p[ok], rtol=1e-9, atol=1e-12)
    okq = np.isfinite(ref_q) & (ref_q > -600)
    np.testing.assert_allclose(lq[okq], ref_q[okq], rtol=1e-9, atol=1e-12)
    assert np.all(np.isfinite(lp)) and np.all(np.diff(lp) >= -1e-15)
    assert np.all(lq <= 0) and np.all(np.diff(lq) <= 1e-15)
    np.testing.assert_allclose(np.exp(lp) + np.exp(lq), 1.0, atol=1e-13)


@pytest.mark.parametrize("n", [1, 2, 5, 20, 60])
def test_continuous_equals_integer_at_integers(n):
    np.testing.assert_allclose(L.log_p_detect_continuous(MUS, float(n)), L.log_p_detect(MUS, n), rtol=1e-9,
                               atol=1e-12)
    np.testing.assert_allclose(L.log_p_miss_continuous(MUS, float(n)), L.log_p_miss(MUS, n), rtol=1e-9,
                               atol=1e-12)


def test_continuous_is_monotone_in_the_threshold():
    a = np.linspace(0.5, 20.0, 400)
    for mu in (0.3, 4.0, 15.0):
        lp = L.log_p_detect_continuous(mu, a)
        assert np.all(np.diff(lp) < 0)


def test_continuous_derivatives_match_differences():
    for a in (0.6, 1.0, 2.3, 4.5, 11.0, 60.0):
        for mu in (1e-3, 0.4, a - 0.3 if a > 0.8 else 0.5, a + 1.0, a + 1.2, 3 * a + 5):
            pm, pa, qm, qa = (float(v) for v in L.d_log_p_continuous(mu, a))
            x = np.array([mu, a])
            T.assert_gradient(lambda v: float(L.log_p_detect_continuous(v[0], v[1])), x, np.array([pm, pa]),
                              rel_step=1e-6)
            T.assert_gradient(lambda v: float(L.log_p_miss_continuous(v[0], v[1])), x, np.array([qm, qa]),
                              rel_step=1e-6)


def test_continuous_rejects_bad_inputs():
    for bad in (0.2, 301.0, np.nan):
        with pytest.raises(ValueError):
            L.log_p_detect_continuous(1.0, bad)
    with pytest.raises(ValueError):
        L.log_p_detect_continuous(-1.0, 3.0)
    assert L.log_p_detect_continuous(0.0, 3.0) == -np.inf
    assert L.log_p_miss_continuous(0.0, 3.0) == 0.0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_continuous_jax_twin(dtype, x64):
    import jax
    import jax.numpy as jnp
    a = np.array([0.5, 1.0, 1.7, 3.0, 5.5, 12.25, 40.0])
    mu = np.geomspace(1e-3, 200, 41)
    A, M = np.meshgrid(a, mu)
    ref_p = L.log_p_detect_continuous(M, A)
    ref_q = L.log_p_miss_continuous(M, A)
    f = jax.jit(lambda m, t: (L.log_p_detect_continuous(m, t), L.log_p_miss_continuous(m, t)))
    jp, jq = f(jnp.asarray(M, dtype), jnp.asarray(A, dtype))
    assert jp.dtype == dtype
    ok = ref_p > -30
    okq = ref_q > -30
    tol = 1e-11 if dtype == "float64" else 3e-4
    np.testing.assert_allclose(np.asarray(jp)[ok], ref_p[ok], rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(jq)[okq], ref_q[okq], rtol=tol, atol=tol)
    gm = jax.vmap(jax.grad(lambda m, t: L.log_p_detect_continuous(m, t), argnums=(0, 1)))
    gq = jax.vmap(jax.grad(lambda m, t: L.log_p_miss_continuous(m, t), argnums=(0, 1)))
    pm, pa, qm, qa = L.d_log_p_continuous(M.ravel(), A.ravel())
    jpm, jpa = gm(jnp.asarray(M.ravel(), dtype), jnp.asarray(A.ravel(), dtype))
    jqm, jqa = gq(jnp.asarray(M.ravel(), dtype), jnp.asarray(A.ravel(), dtype))
    sel, selq = ok.ravel(), okq.ravel()
    gtol = 1e-9 if dtype == "float64" else 2e-3
    for got, want, s in ((jpm, pm, sel), (jpa, pa, sel), (jqm, qm, selq), (jqa, qa, selq)):
        got = np.asarray(got, np.float64)[s]
        bad = np.abs(got - want[s]) > gtol * np.maximum(1, np.abs(want[s]))
        assert not bad.any(), (got[bad][:5], want[s][bad][:5])
    if dtype == "float64":      # second derivatives exist (Fisher information by autodiff)
        h = jax.hessian(lambda v: L.log_p_detect_continuous(v[0], v[1]))(jnp.asarray([3.0, 2.5]))
        assert np.all(np.isfinite(np.asarray(h)))
        up, dn = (np.array(L.d_log_p_continuous(3.0 + s, 2.5))[:2] for s in (1e-5, -1e-5))
        fd = (up - dn) / 2e-5
        np.testing.assert_allclose(np.asarray(h)[0], fd, rtol=1e-6, atol=1e-8)


# ------------------------------------------------------------------------------------------------ turn-on
def test_turn_on_reduces_to_the_continuous_detection():
    mu = np.geomspace(0.05, 80, 50)
    ls, lm = L.turn_on_logs(mu, 4.3)
    np.testing.assert_allclose(ls, L.log_p_detect_continuous(mu, 4.3), rtol=1e-14)
    np.testing.assert_allclose(lm, L.log_p_miss_continuous(mu, 4.3), rtol=1e-14)
    le = np.log(0.03)
    ls, lm = L.turn_on_logs(mu, 4.3, log_inefficiency=le)
    np.testing.assert_allclose(np.exp(ls), 0.97 * np.exp(L.log_p_detect_continuous(mu, 4.3)), rtol=1e-12)
    np.testing.assert_allclose(np.exp(ls) + np.exp(lm), 1.0, atol=1e-13)
    assert np.all(lm >= le - 1e-12)       # never below the plateau inefficiency


def _jitter_reference(t, w, mu, f=special.gammainc):
    """E over a ~ Normal(t, w) of f(clip(a, MIN, MAX), mu): the masses beyond the limits exactly, quad inside."""
    lo, hi = D.MIN_THRESHOLD, D.MAX_THRESHOLD
    inner, _ = integrate.quad(lambda a: f(a, mu) * stats.norm.pdf(a, t, w), lo, min(hi, t + 14 * w),
                              epsabs=1e-15, epsrel=1e-12, limit=400)
    return stats.norm.cdf(lo, t, w) * f(lo, mu) + stats.norm.sf(hi, t, w) * f(hi, mu) + inner


@pytest.mark.parametrize("t, w", [(4.0, 0.8), (1.0, 1.0), (0.6, 2.0), (2.0, 3.0), (3.5, 0.6), (8.0, 0.05)])
def test_turn_on_jitter_matches_quadrature(t, w):
    for mu in (0.7, 1.0, 2.5, 4.0, 6.5, 15.0, 40.0):
        ls, lm = L.turn_on_logs(mu, t, width=w)
        np.testing.assert_allclose(np.exp(ls), _jitter_reference(t, w, mu), rtol=1e-8, atol=1e-15)
        np.testing.assert_allclose(np.exp(lm), _jitter_reference(t, w, mu, special.gammaincc), rtol=1e-8,
                                   atol=1e-15)
        np.testing.assert_allclose(np.exp(ls) + np.exp(lm), 1.0, atol=1e-12)


def test_turn_on_jitter_widens_the_turn_on():
    t, w = 4.0, 0.8
    lo = L.turn_on_logs(2.0, t, width=w)[0] - L.log_p_detect_continuous(2.0, t)
    hi = L.turn_on_logs(12.0, t, width=w)[0] - L.log_p_detect_continuous(12.0, t)
    assert lo > 0 > hi


def test_turn_on_zero_light_rows_have_finite_gradients():
    nll, g = L.turn_on_nll([0.0, 2.0], [3.0, 3.0], [0.0, 1.0], width=[0.5, 0.5],
                           log_inefficiency=np.log([0.01, 0.01]), grad=True)
    assert np.all(np.isfinite(nll)) and np.all(np.isfinite(g))
    np.testing.assert_allclose(nll[0], 0.0, atol=1e-13)     # nothing is seen without light
    nll, g = L.turn_on_nll([0.0], [3.0], [0.0], width=[0.5], grad=True)
    assert np.all(np.isfinite(g))
    with pytest.raises(ValueError):
        L.turn_on_logs(1.0, 3.0, width=0.0)


def test_turn_on_gradients_match_differences():
    rows = [(0.8, 3.0, 0.5, np.log(0.02), 1.0), (4.0, 4.3, 0.9, np.log(0.1), 0.0), (12.0, 5.0, 0.3, np.log(1e-3), 1.0),
            (2.0, 1.2, 0.6, np.log(0.05), 0.4), (1.0, 1.0, 1.0, np.log(0.01), 0.0), (0.7, 0.6, 2.0, np.log(0.02), 1.0),
            (3.0, 2.0, 3.0, np.log(0.05), 0.0), (6.0, 5.0, 0.1, np.log(0.01), 1.0)]
    for mu, t, w, le, s in rows:
        x = np.array([mu, t, w, le])
        _, g = L.turn_on_nll(mu, t, s, width=w, log_inefficiency=le, grad=True)

        def f(v):
            return float(L.turn_on_nll(v[0], v[1], s, width=v[2], log_inefficiency=v[3]))
        T.assert_gradient(f, x, np.asarray(g).ravel(), rel_step=1e-6)
    # no jitter, no plateau: zero columns
    _, g = L.turn_on_nll(3.0, 2.0, 1.0, grad=True)
    assert g.shape == (4,) and g[2] == 0 and g[3] == 0


def _turn_on_rows(rng, n):
    mu = np.exp(rng.uniform(np.log(0.5), np.log(30.0), n))
    return mu


def _sample_turn_on(rng, mu, t, w, eps):
    """The generative model: plateau loss, then a jittered threshold reached by the photoelectron arrivals
    (Gamma(a, 1) <= mu)."""
    a = np.clip(t + w * rng.standard_normal(mu.shape), D.MIN_THRESHOLD, D.MAX_THRESHOLD)
    return (rng.random(mu.shape) >= eps) & (rng.gamma(a) <= mu)


def test_turn_on_expected_score_zero():
    mu = np.geomspace(0.5, 30, 60)
    truth = np.array([4.3, np.log(0.7), np.log(0.02)])

    def unpack(th):
        return dict(width=np.exp(th[1]), log_inefficiency=th[2])

    asimov = np.exp(L.turn_on_logs(mu, truth[0], **unpack(truth))[0])

    def nll(th):
        return float(L.turn_on_nll(mu, th[0], asimov, **unpack(th)).sum())

    def grad(th):
        _, g = L.turn_on_nll(mu, th[0], asimov, **unpack(th), grad=True)
        return np.array([g[:, 1].sum(), (g[:, 2] * np.exp(th[1])).sum(), g[:, 3].sum()])

    T.expected_gradient_zero(nll, truth, grad=grad, tol=1e-10).assert_ok()


def test_turn_on_closure_on_sampled_rows():
    rng = np.random.default_rng(11)
    truth = np.array([4.3, np.log(0.7), np.log(0.02)])
    mu = _turn_on_rows(rng, 6000)
    seen = _sample_turn_on(rng, mu, truth[0], np.exp(truth[1]), np.exp(truth[2])).astype(float)

    def nll_grad(th):
        nll, g = L.turn_on_nll(mu, th[0], seen, width=np.exp(th[1]), log_inefficiency=th[2], grad=True)
        return nll.sum(), np.array([g[:, 1].sum(), (g[:, 2] * np.exp(th[1])).sum(), g[:, 3].sum()])

    res = optimize.minimize(nll_grad, np.array([3.5, np.log(1.0), np.log(0.05)]), jac=True, method="L-BFGS-B",
                            bounds=[(1.0, 20.0), (np.log(0.05), np.log(5.0)), (np.log(1e-5), np.log(0.5))])
    assert res.success, res.message
    H = np.empty((3, 3))
    for i in range(3):
        e = np.zeros(3)
        e[i] = 1e-5
        H[i] = (nll_grad(res.x + e)[1] - nll_grad(res.x - e)[1]) / 2e-5
    sig = np.sqrt(np.diag(np.linalg.inv(0.5 * (H + H.T))))
    pull = (res.x - truth) / sig
    assert np.all(np.abs(pull) < 4), (res.x, sig, pull)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_turn_on_jax_twin(dtype, x64):
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(3)
    n = 64
    mu = np.exp(rng.uniform(np.log(0.5), np.log(30.0), n))
    t = rng.uniform(1.5, 6.0, n)
    w = rng.uniform(0.1, 1.0, n)
    le = np.log(rng.uniform(1e-3, 0.1, n))
    s = (rng.random(n) < 0.5).astype(float)
    ref, gref = L.turn_on_nll(mu, t, s, width=w, log_inefficiency=le, grad=True)
    J = [jnp.asarray(v, dtype) for v in (mu, t, w, le)]
    f = jax.jit(lambda m, a, ww, e: L.turn_on_nll(m, a, jnp.asarray(s, dtype), width=ww, log_inefficiency=e))
    out = f(*J)
    assert out.dtype == dtype
    tol = 1e-10 if dtype == "float64" else 5e-4
    np.testing.assert_allclose(np.asarray(out), ref, rtol=tol, atol=tol)
    g = jax.grad(lambda m, a, ww, e: jnp.sum(f(m, a, ww, e)), argnums=(0, 1, 2, 3))(*J)
    gtol = 1e-8 if dtype == "float64" else 5e-3
    np.testing.assert_allclose(np.stack([np.asarray(v, np.float64) for v in g], -1), gref, rtol=gtol, atol=gtol)
    # without jitter and plateau the JAX path matches too
    np.testing.assert_allclose(np.asarray(L.turn_on_logs(J[0], J[1])[0]), L.log_p_detect_continuous(mu, t),
                               rtol=tol, atol=tol)


# ------------------------------------------------------------------------------------------------ Borel tail
def _borel_survival(lam, k):
    n = np.arange(1, 600)
    p = np.exp(-lam * n + (n - 1) * np.log(lam * n) - special.gammaln(n + 1)) if lam > 0 else (n == 1) * 1.0
    return p[n >= k].sum()


def test_borel_tail_integer_and_dither():
    for lam in (0.0, 0.03, 0.1, 0.3, 0.5):
        k = np.arange(1, 9)
        got = D.log_p_borel_at_least(lam, k.astype(float))
        want = np.log(np.maximum([_borel_survival(lam, kk) for kk in k], np.finfo(float).tiny))
        fin = want > -600
        np.testing.assert_allclose(got[fin], want[fin], rtol=1e-10, atol=1e-12)
        if lam > 0:                                   # linear in S between integers (uniform dither)
            t = np.array([1.0, 1.3, 2.5, 3.75])
            s0 = np.array([_borel_survival(lam, int(np.floor(x))) for x in t])
            s1 = np.array([_borel_survival(lam, int(np.floor(x)) + 1) for x in t])
            f = t - np.floor(t)
            np.testing.assert_allclose(np.exp(D.log_p_borel_at_least(lam, t)), (1 - f) * s0 + f * s1, rtol=1e-12)
    assert D.log_p_borel_at_least(0.1, 0.7) == 0.0
    with pytest.raises(ValueError):
        D.log_p_borel_at_least(0.8, 2.0)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_borel_tail_jax(dtype, x64):
    import jax
    import jax.numpy as jnp
    lam = np.array([0.02, 0.06, 0.1, 0.2])
    t = np.array([1.5, 2.2, 3.0, 4.6])
    ref = D.log_p_borel_at_least(lam, t, kmax=6)
    out = jax.jit(lambda l, x: D.log_p_borel_at_least(l, x, kmax=6))(jnp.asarray(lam, dtype), jnp.asarray(t, dtype))
    assert out.dtype == dtype
    tol = 1e-11 if dtype == "float64" else 1e-4
    np.testing.assert_allclose(np.asarray(out), ref, rtol=tol, atol=tol)
    g = jax.grad(lambda x: jnp.sum(D.log_p_borel_at_least(jnp.asarray(lam, dtype), x, kmax=6)))(jnp.asarray(t, dtype))
    assert np.all(np.asarray(g) < 0)
    with pytest.raises(ValueError):
        D.log_p_borel_at_least(jnp.asarray(lam), jnp.asarray(t))


# ------------------------------------------------------------------------------------------------ remainder
def test_remainder_single_bin_closed_form():
    n, T_, k, r = 50.0, 10.0, 3.0, 4.0
    fit = L.fit_remainder(n, T_, k, r)
    assert not fit.censored
    np.testing.assert_allclose(fit.scale, (n / T_ - k) / r, rtol=1e-10)

    def f(s):
        return float(L.remainder_nll(n, T_, k, r, s))
    f0 = f(fit.scale)
    np.testing.assert_allclose([f(fit.lower) - f0, f(fit.upper) - f0, f(fit.limit) - f0], [0.5, 0.5, 2.705543454 / 2],
                               rtol=1e-8)
    assert fit.lower < fit.scale < fit.upper < fit.limit
    # the physics alone explains the counts: censored at zero, the interval starts there
    fit = L.fit_remainder(20.0, 10.0, 3.0, 4.0)
    assert fit.censored and fit.scale == 0.0 and fit.lower == 0.0 and fit.upper > 0
    np.testing.assert_allclose(float(L.remainder_nll(20.0, 10.0, 3.0, 4.0, fit.limit))
                               - float(L.remainder_nll(20.0, 10.0, 3.0, 4.0, 0.0)), 2.705543454 / 2, rtol=1e-8)


def test_remainder_gradient_and_errors():
    n = np.array([3.0, 0.0, 12.0])
    T_ = np.array([2.0, 1.0, 5.0])
    k = np.array([0.5, 0.2, 1.0])
    r = np.array([1.0, 0.3, 0.6])
    _, g = L.remainder_nll(n, T_, k, r, 0.7, grad=True)
    T.assert_gradient(lambda s: float(L.remainder_nll(n, T_, k, r, s[0]).sum()), np.array([0.7]), np.array([g.sum()]))
    with pytest.raises(ValueError):
        L.fit_remainder([1.0], [1.0], [0.0], [0.0])
    with pytest.raises(ValueError):
        L.fit_remainder([1.0], [0.0], [1.0], [1.0])


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_remainder_jax(dtype, x64):
    import jax
    import jax.numpy as jnp
    n = np.array([3.0, 0.0, 12.0])
    args = [np.array([2.0, 1.0, 5.0]), np.array([0.5, 0.2, 1.0]), np.array([1.0, 0.3, 0.6])]
    ref, gref = L.remainder_nll(n, *args, 0.7, grad=True)
    J = [jnp.asarray(v, dtype) for v in (n, *args)]
    out = L.remainder_nll(*J, jnp.asarray(0.7, dtype))
    assert out.dtype == dtype
    tol = 1e-12 if dtype == "float64" else 1e-5
    np.testing.assert_allclose(np.asarray(out), ref, rtol=tol, atol=tol)
    g = jax.grad(lambda s: jnp.sum(L.remainder_nll(*J, s)))(jnp.asarray(0.7, dtype))
    np.testing.assert_allclose(float(g), gref.sum(), rtol=10 * tol)


def test_remainder_closure_and_coverage():
    rng = np.random.default_rng(7)
    nb = 40
    T_ = rng.uniform(5.0, 20.0, nb)
    k = rng.uniform(0.5, 2.0, nb)
    r = rng.uniform(0.2, 1.0, nb)
    inside, censored = 0, 0
    trials = 200
    for _ in range(trials):
        n = rng.poisson(T_ * (k + 0.3 * r))
        fit = L.fit_remainder(n, T_, k, r)
        inside += fit.lower <= 0.3 <= fit.upper
        censored += fit.censored
    assert 0.60 <= inside / trials <= 0.76          # 68% interval
    assert censored < trials * 0.05                 # the truth is several sigma above zero
    # truth at zero: about half the fits are censored
    cens = sum(L.fit_remainder(rng.poisson(T_ * k), T_, k, r).censored for _ in range(200))
    assert 70 <= cens <= 130
