"""Asimov-forecast tools: the expected information of the censored crossing likelihood (against a direct 2D
quadrature of the score outer product, the uncensored closed form and a Monte Carlo of sampled outcomes), the
calibration spectra (normalisation, NumPy = JAX in float64 and float32, gradients), and the Fisher-matrix helpers
(Poisson and chained information, per-block Schur profiling against a dense inverse, weak directions, block
correlations, fixed-block bias and the joint-versus-sequential rule)."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy import stats  # noqa: E402

from hepsimlib import likelihood as L  # noqa: E402
from hepsimlib.fit import fisher as F  # noqa: E402

REF = np.log(8.0)


def _pred_sel(**kw):
    p = dict(mu_logq=np.log(8.0), mu_t=3.0, log_sigma_q=np.log(0.4), log_sigma_t=np.log(1.2), walk=0.9, logq_ref=REF)
    p.update({k: v for k, v in kw.items() if k in p})
    s = dict(log_threshold=np.log(4.0), t_lo=-1.0, t_hi=6.0)
    s.update({k: v for k, v in kw.items() if k in s})
    return L.CrossingPrediction(**p), L.Selection(**s)


CASES = [dict(), dict(mu_logq=np.log(3.0)), dict(mu_logq=np.log(40.0), walk=-0.5), dict(walk=0.0),
         dict(mu_t=8.0, log_sigma_t=np.log(3.0)), dict(log_threshold=np.log(30.0))]


def _miss_parts(pred, sel):
    """P(miss), d log P(miss) in the five predictors (analytic) and D = d P(miss) / d log_threshold (four-point
    Richardson difference)."""
    nll, g = L.censored_nll(pred, sel, False, grad=True)

    def pm(dl):
        return float(np.exp(-L.censored_nll(pred, sel._replace(log_threshold=sel.log_threshold + dl), False)))
    h = 1e-3
    D = (8 * (pm(h) - pm(-h)) - (pm(2 * h) - pm(-2 * h))) / (12 * h)
    return float(np.exp(-nll)), -np.ravel(g), D


def _scores(pred, sel):
    """Score vectors (predictors, log_threshold) of a selected pulse (predictor part per point, see below) and of a
    miss: the threshold score is that of the detection outcome, -D / P(seen) when seen, D / P(miss) on a miss."""
    pm, s_miss, D = _miss_parts(pred, sel)
    return pm, np.r_[s_miss, D / pm], -D / (1 - pm)


def _direct_information(pred, sel, n=160):
    """Seen part: Gauss-Legendre in (log q, t) over the selected region of density x score score^T, with the density
    and predictor scores from censored_nll itself; silent part: P(miss) times the outer product of the miss score."""
    sq = np.exp(pred.log_sigma_q)
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = sel.log_threshold, max(sel.log_threshold, pred.mu_logq) + 12 * sq
    lq = 0.5 * (b - a) * (x + 1) + a
    t = 0.5 * (sel.t_hi - sel.t_lo) * (x + 1) + sel.t_lo
    LQ, TT = np.meshgrid(lq, t, indexing="ij")
    W = np.outer(w * 0.5 * (b - a), w * 0.5 * (sel.t_hi - sel.t_lo)).ravel()
    m = LQ.size
    pr = L.CrossingPrediction(*(np.full(m, v) for v in pred))
    sl = L.Selection(*(np.full(m, v) for v in sel))
    nll, g = L.censored_nll(pr, sl, np.ones(m, bool), LQ.ravel(), TT.ravel(), grad=True)
    pm, sm, s_thr_seen = _scores(pred, sel)
    s = np.c_[-g, np.full(m, s_thr_seen)]
    info = np.einsum("n,ni,nj->ij", W * np.exp(-nll), s, s)
    return info + pm * np.outer(sm, sm), pm


@pytest.mark.parametrize("case", range(len(CASES)))
def test_censored_information_matches_direct_quadrature(case):
    pred, sel = _pred_sel(**CASES[case])
    got, p_seen = L.censored_information(pred, sel, return_p_seen=True)
    ref, pm = _direct_information(pred, sel)
    assert got.shape == (6, 6)
    assert abs(float(p_seen) + pm - 1) < 1e-10
    # predictor block in the reference's units; the threshold row as correlations (its scale is a difference
    # quotient in the reference) and its diagonal to the difference's accuracy
    scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))[:5, :5]
    np.testing.assert_allclose(got[:5, :5] / scale, ref[:5, :5] / scale, atol=2e-7)
    if ref[5, 5] > 0:
        cg = got / np.sqrt(np.outer(np.diag(got), np.diag(got)))
        cr = ref / np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
        np.testing.assert_allclose(cg[5], cr[5], atol=1e-6)
        np.testing.assert_allclose(got[5, 5], ref[5, 5], rtol=1e-4)
    assert np.all(np.linalg.eigvalsh(got) > -1e-10 * np.abs(got).max())


def test_censored_information_uncensored_limit():
    """No threshold and an infinite window: the closed form of the two-Gaussian model; nothing on log_threshold."""
    c, sq, st = 0.3, 0.4, 1.2
    pred, sel = _pred_sel(mu_logq=REF + c, log_sigma_q=np.log(sq), log_sigma_t=np.log(st))
    sel = sel._replace(log_threshold=-np.inf, t_lo=-np.inf, t_hi=np.inf)
    got = L.censored_information(pred, sel)
    ref = np.zeros((6, 6))
    ref[0, 0] = 1 / sq ** 2
    ref[1, 1] = 1 / st ** 2
    ref[2, 2] = ref[3, 3] = 2.0
    ref[4, 4] = (c ** 2 + sq ** 2) / st ** 2
    ref[1, 4] = ref[4, 1] = -c / st ** 2
    ref[2, 4] = ref[4, 2] = 0.0
    np.testing.assert_allclose(got, ref, atol=1e-10)


def test_miss_score_without_threshold():
    """No charge threshold, a finite window: the miss is the time window alone; its score is finite and matches finite
    differences, and the information keeps E[score] = 0 (seen part + miss part)."""
    from hepsimlib import testing as T
    pred, sel = _pred_sel()
    sel = sel._replace(log_threshold=-np.inf)
    nll, g = L.censored_nll(pred, sel, False, grad=True)
    assert np.all(np.isfinite(g)) and 0 < np.exp(-nll) < 0.2

    def f(eta):
        p = pred._replace(mu_logq=eta[0], mu_t=eta[1], log_sigma_q=eta[2], log_sigma_t=eta[3], walk=eta[4])
        return float(L.censored_nll(p, sel, False))
    x = np.array([pred.mu_logq, pred.mu_t, pred.log_sigma_q, pred.log_sigma_t, pred.walk])
    T.assert_gradient(f, x, np.ravel(g), rtol=1e-6)
    I = L.censored_information(pred, sel)
    assert np.all(np.isfinite(I)) and I[1, 1] > 0 and np.all(I[5] == 0)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_censored_information_jax_twin(dtype, x64):
    """JAX inputs: the information in the input dtype, jit-compiled, equal to NumPy's (every CASES row and a batch
    with no threshold, a far-off threshold and an open window), and the closed-form miss gradient equal to NumPy's."""
    import jax
    import jax.numpy as jnp
    rows = [_pred_sel(**c) for c in CASES]
    rows.append(_pred_sel(mu_logq=REF - 30.0))
    pr0, sl0 = _pred_sel()
    rows.append((pr0, sl0._replace(log_threshold=-np.inf)))
    rows.append((pr0, sl0._replace(t_lo=-np.inf, t_hi=np.inf)))
    pred = L.CrossingPrediction(*(np.array([np.broadcast_to(r[0][j], ()) for r in rows], float) for j in range(6)))
    sel = L.Selection(*(np.array([np.broadcast_to(r[1][j], ()) for r in rows], float) for j in range(3)))
    ref, ps_ref = L.censored_information(pred, sel, return_p_seen=True)
    _, gref = L.censored_nll(pred, sel, np.zeros(len(rows), bool), grad=True)
    jp = L.CrossingPrediction(*(jnp.asarray(v, dtype) for v in pred))
    js = L.Selection(*(jnp.asarray(v, dtype) for v in sel))
    got, ps = jax.jit(lambda p, s: L.censored_information(p, s, return_p_seen=True))(jp, js)
    assert got.dtype == dtype and got.shape == ref.shape
    scale = np.sqrt(np.outer(np.diag(ref.sum(0)), np.diag(ref.sum(0)))) / len(rows)
    tol = 1e-10 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(np.asarray(got, float) / scale, ref / scale, atol=tol)
    np.testing.assert_allclose(np.asarray(ps, float), ps_ref, atol=tol)
    _, gj = L.censored_nll(jp, js, jnp.zeros(len(rows), bool), grad=True)
    assert gj.dtype == dtype
    fin = np.isfinite(gref)
    if dtype == "float64":
        np.testing.assert_array_equal(np.isfinite(np.asarray(gj)), fin)
    fin &= np.isfinite(np.asarray(gj))
    assert fin.sum() >= 5 * (len(rows) - 2)
    np.testing.assert_allclose(np.asarray(gj, float)[fin], gref[fin], rtol=tol, atol=tol)


def test_borel_gradient_at_zero(x64):
    import jax
    import jax.numpy as jnp
    for n, ref in ((1, -1.0), (2, 1.0), (3, 0.0)):
        gr = jax.grad(lambda lam: L.borel_pmf(jnp.asarray(float(n)), lam))(jnp.asarray(0.0))
        assert abs(float(gr) - ref) < 1e-12, (n, float(gr))


def test_censored_information_monte_carlo_and_batch():
    """Sampled outcomes: mean score zero and the mean outer product equal to the information; a batch of crossings
    gives each crossing's own matrix."""
    pred, sel = _pred_sel()
    rng = np.random.default_rng(7)
    n = 200_000
    sq, st = np.exp(pred.log_sigma_q), np.exp(pred.log_sigma_t)
    lq = rng.normal(pred.mu_logq, sq, n)
    t = rng.normal(pred.mu_t - pred.walk * (lq - REF), st)
    seen = (lq >= sel.log_threshold) & (t >= sel.t_lo) & (t <= sel.t_hi)
    pr = L.CrossingPrediction(*(np.full(n, v) for v in pred))
    sl = L.Selection(*(np.full(n, v) for v in sel))
    _, g = L.censored_nll(pr, sl, seen, np.where(seen, lq, np.nan), np.where(seen, t, np.nan), grad=True)
    _, sm, s_thr_seen = _scores(pred, sel)
    s = np.where(seen[:, None], np.c_[-g, np.full(n, s_thr_seen)], sm[None, :])
    mean, err = s.mean(0), s.std(0) / np.sqrt(n)
    assert np.all(np.abs(mean) < 5 * err + 1e-12)
    ss = np.einsum("ni,nj->nij", s, s)
    I_mc, I_err = ss.mean(0), ss.std(0) / np.sqrt(n)
    I = L.censored_information(pred, sel)
    assert np.all(np.abs(I - I_mc) < 5 * I_err + 1e-9)

    pb, sb = _pred_sel(mu_logq=np.log([3.0, 8.0, 40.0]), mu_t=np.array([3.0, 8.0, -2.0]))
    batch = L.censored_information(pb, sb)
    assert batch.shape == (3, 6, 6)
    for i in range(3):
        one = L.censored_information(pb._replace(mu_logq=pb.mu_logq[i], mu_t=pb.mu_t[i]), sb)
        np.testing.assert_allclose(batch[i], one, rtol=1e-12, atol=1e-14)


# ------------------------------------------------------------------------------------------------ spectra
def test_borel_normalisation_and_mean():
    n = np.arange(1, 400)
    for lam in (0.0, 0.05, 0.2, 0.5):
        p = L.borel_pmf(n, lam)
        assert abs(p.sum() - 1) < 1e-9
        assert abs((n * p).sum() - 1 / (1 - lam)) < 1e-6
    np.testing.assert_allclose(L.borel_pmf(np.array([1, 2, 3]), 0.0), [1, 0, 0])


def test_spe_spectrum_counts_and_peaks():
    edges = np.linspace(-1.0, 15.0, 641)
    lam, gain = 0.1, 1.0
    mu = L.spe_spectrum(edges, 1e5, gain, 0.0, 0.1, 0.05, lam, n_max=12)
    mass = L.borel_pmf(np.arange(1, 13), lam).sum()
    assert abs(mu.sum() / 1e5 - mass) < 1e-9
    # mass between half-integers is the Borel probability of each cell count
    c = 0.5 * (edges[1:] + edges[:-1])
    for k in (1, 2, 3):
        sel = (c > k - 0.5) & (c < k + 0.5)
        assert abs(mu[sel].sum() / 1e5 - float(L.borel_pmf(k, lam))) < 5e-5    # neighbouring peaks' 4.5-sigma tails
    # broadcasting over a batch of gains
    batch = L.spe_spectrum(edges, 1e5, np.array([0.9, 1.0, 1.1]), 0.0, 0.1, 0.05, lam)
    assert batch.shape == (3, 640)
    np.testing.assert_allclose(batch[1], mu, rtol=1e-12)


def test_delay_spectrum_is_the_first_arrival_law():
    edges = np.linspace(0.0, 4000.0, 401)
    rate, p_ap, taus, wts = 1e-3, 0.2, np.array([5.0, 50.0]), np.array([0.7, 0.3])
    mu = L.delay_spectrum(edges, 1e4, rate, p_ap, taus, wts)
    surv = lambda t: np.exp(-rate * t - p_ap * (wts * -np.expm1(-t / taus)).sum())   # noqa: E731
    assert abs(mu.sum() - 1e4 * (1 - surv(4000.0))) < 1e-8
    # no afterpulses: an exponential at the dark rate
    mu0 = L.delay_spectrum(edges, 1e4, rate, 0.0, taus, wts)
    np.testing.assert_allclose(mu0, 1e4 * (stats.expon.cdf(edges[1:], scale=1 / rate)
                                           - stats.expon.cdf(edges[:-1], scale=1 / rate)), rtol=1e-10)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_spectra_jax_twin_and_gradients(dtype, x64):
    import jax
    import jax.numpy as jnp
    from hepsimlib.testing.gradcheck import check_gradient
    e_spe = np.linspace(0.35, 6.0, 114)
    e_del = np.linspace(150.0, 2000.0, 38)
    taus = np.array([5.0, 50.0])
    p0 = np.array([1.0, 0.02, 0.12, 0.08, 0.06, 1.0, 0.1])      # p0[5]: dark rate in 1e-3 / ns
    w = np.linspace(0.5, 1.5, 113)
    v = np.linspace(0.5, 1.5, 37)

    def spe(p, xp_edges):
        return L.spe_spectrum(xp_edges, 3e4, p[0], p[1], p[2], p[3], p[4])

    def dly(p, xp_edges, xp_taus):
        return L.delay_spectrum(xp_edges, 3e4, 1e-3 * p[5], p[6], xp_taus)

    ref_s, ref_d = spe(p0, e_spe), dly(p0, e_del, taus)
    pj = jnp.asarray(p0, dtype)
    js = spe(pj, jnp.asarray(e_spe, dtype))
    jd = dly(pj, jnp.asarray(e_del, dtype), jnp.asarray(taus, dtype))
    assert js.dtype == dtype and jd.dtype == dtype
    tol = 1e-10 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(np.asarray(js), ref_s, rtol=tol, atol=tol * ref_s.max())
    np.testing.assert_allclose(np.asarray(jd), ref_d, rtol=tol, atol=tol * ref_d.max())

    def f(p):
        es, ed, tt = (jnp.asarray(a, p.dtype) for a in (e_spe, e_del, taus))
        return jnp.sum(w * jnp.log(spe(p, es))) + jnp.sum(v * jnp.log(dly(p, ed, tt)))

    check_gradient(f, p0, dtype=dtype).assert_ok()
    assert np.all(np.isfinite(np.asarray(jax.grad(f)(pj))))


# ------------------------------------------------------------------------------------------------ Fisher helpers
def test_poisson_and_chain_information():
    rng = np.random.default_rng(1)
    J = rng.normal(size=(30, 4))
    mu = rng.uniform(0.5, 5.0, 30)
    mu[3] = 0.0
    ok = mu > 0
    np.testing.assert_allclose(F.poisson_information(J, mu), J[ok].T @ np.diag(1 / mu[ok]) @ J[ok], rtol=1e-12)
    Jr = rng.normal(size=(20, 3, 4))
    A = rng.normal(size=(20, 3, 3))
    Ir = A @ np.swapaxes(A, 1, 2)
    wt = rng.uniform(0, 2, 20)
    ref = sum(wt[r] * Jr[r].T @ Ir[r] @ Jr[r] for r in range(20))
    np.testing.assert_allclose(F.chain_information(Jr, Ir, wt), ref, rtol=1e-12)


def _random_blocks(rng, p=5, B=7, k=3):
    n = p + B * k
    A = rng.normal(size=(n + 10, n))
    H = A.T @ A
    # zero the couplings between different blocks (block-arrow structure)
    for i in range(B):
        for j in range(B):
            if i != j:
                H[p + i * k:p + (i + 1) * k, p + j * k:p + (j + 1) * k] = 0.0
    H += n * np.eye(n)
    Hgb = np.stack([H[:p, p + i * k:p + (i + 1) * k] for i in range(B)])
    Hbb = np.stack([H[p + i * k:p + (i + 1) * k, p + i * k:p + (i + 1) * k] for i in range(B)])
    return H, H[:p, :p], Hgb, Hbb


def test_profile_blocks_matches_dense_inverse():
    rng = np.random.default_rng(2)
    p, B, k = 5, 7, 3
    H, Hgg, Hgb, Hbb = _random_blocks(rng, p, B, k)
    S, cov_blocks = F.profile_blocks(Hgg, Hgb, Hbb)
    C = np.linalg.inv(H)
    np.testing.assert_allclose(np.linalg.inv(S), C[:p, :p], rtol=1e-10)
    cb = cov_blocks(np.linalg.inv(S))
    for i in range(B):
        np.testing.assert_allclose(cb[i], C[p + i * k:p + (i + 1) * k, p + i * k:p + (i + 1) * k], rtol=1e-10)
    # a fixed nuisance drops out: same as deleting its row and column
    fixed = np.zeros((B, k), bool)
    fixed[2, 1] = fixed[5, 0] = True
    keep = np.r_[np.arange(p), p + np.flatnonzero(~fixed.ravel())]
    Cr = np.linalg.inv(H[np.ix_(keep, keep)])
    S2, cov2 = F.profile_blocks(Hgg, Hgb, Hbb, fixed_blocks=fixed)
    np.testing.assert_allclose(np.linalg.inv(S2), Cr[:p, :p], rtol=1e-10)
    cb2 = cov2(np.linalg.inv(S2))
    assert cb2[2, 1, 1] == 0 and cb2[5, 0, 0] == 0
    j = p + np.flatnonzero(~fixed.ravel()).tolist().index(2 * k + 2)
    np.testing.assert_allclose(cb2[2, 2, 2], Cr[j, j], rtol=1e-10)


def test_weak_directions_and_block_tools():
    # two strongly anti-correlated parameters plus an independent one
    C = np.array([[1.0, -0.99, 0.0], [-0.99, 1.0, 0.0], [0.0, 0.0, 4.0]])
    H = np.linalg.inv(C)
    wd = F.weak_directions(H, ["a", "b", "c"])
    assert len(wd) == 3 and wd[0]["eigenvalue"] < wd[-1]["eigenvalue"]
    # unit-diagonal scaling of the information: eigenvalues 1 -+ rho and 1
    np.testing.assert_allclose(sorted(d["eigenvalue"] for d in wd), [0.01, 1.0, 1.99], rtol=1e-8)
    # a singular information still gives its directions, the degenerate one with eigenvalue zero
    Hs = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    ws = F.weak_directions(Hs)
    assert abs(ws[0]["eigenvalue"]) < 1e-12 and ws[0]["sigma"] == float("inf")
    assert set(wd[0]["loadings"]) == {"a", "b"}
    r, m = F.block_correlations(C, [0], [1, 2])
    np.testing.assert_allclose(r, [[-0.99, 0.0]], atol=1e-12)
    assert abs(m - 0.99) < 1e-12
    # fixed-block bias: delta_a = -H_aa^-1 H_ab delta_b
    M = F.fixed_block_bias(H, [0], [1])
    np.testing.assert_allclose(M, -H[0, 1] / H[0, 0], rtol=1e-12)
    np.testing.assert_allclose(F.fixed_block_bias(H, [0], [1], [0.5]), 0.5 * M[:, 0], rtol=1e-12)


def test_sequential_assessment_rule():
    # weak coupling: sequential is fine
    C = np.diag([1.0, 2.0, 0.5, 3.0])
    C[0, 2] = C[2, 0] = 0.05 * np.sqrt(1.0 * 0.5)
    out = F.sequential_assessment(np.linalg.inv(C), [0, 1], [2, 3], names=list("abcd"))
    assert out["sequential"] and out["max_abs_rho"] < 0.3 and out["max_bias_sigma"] < 0.3
    assert out["names_a"] == ["a", "b"] and out["names_b"] == ["c", "d"]
    # strong coupling: joint
    C[0, 2] = C[2, 0] = 0.6 * np.sqrt(1.0 * 0.5)
    H = np.linalg.inv(C)
    out = F.sequential_assessment(H, [0, 1], [2, 3])
    assert not out["sequential"]
    assert abs(out["max_abs_rho"] - 0.6) < 1e-12
    # the propagated bias is the induced shift of a for a one-sigma (first-fit) shift of c, in sequential sigma
    M = F.fixed_block_bias(H, [0, 1], [2, 3])
    sa = 1 / np.sqrt(np.diag(H)[:2])
    sb = 1 / np.sqrt(np.diag(H)[2:])
    np.testing.assert_allclose(out["bias_per_parameter"], np.abs(M * sb) / sa[:, None], rtol=1e-12)
    np.testing.assert_allclose(out["sigma_a_joint"], np.sqrt(np.diag(C)[:2]), rtol=1e-12)
    # a mask selects the same parameters as indices
    with pytest.raises(ValueError):
        F.sequential_assessment(H, [0], [2, 3])                    # parameter 1 in neither block
    with pytest.raises(np.linalg.LinAlgError):
        F.sequential_assessment(np.diag([1.0, 1.0, 0.0, 1.0]), [0, 1], [2, 3])
    mask = np.array([True, True, False, False])
    out2 = F.sequential_assessment(H, mask, ~mask)
    np.testing.assert_allclose(out2["bias_propagated"], out["bias_propagated"])
