"""hepsimlib.fit.blockfit: block-arrow Hessians from Hessian-vector products and the Schur-eliminated Newton fit.

Toys: B blocks of Poisson counts whose log expectation is linear in the shared parameters theta and in the block's
own nuisances nu_b (a per-event track or a per-channel response), and a linear Gaussian model whose least-squares
solution and covariance are known in closed form. Every test needs JAX; the Hessian and dtype tests run in float32
and float64.
"""
import numpy as np
import pytest

from hepsimlib import fit
from hepsimlib.fit import blockfit as BL

pytest.importorskip("jax")

DTYPES = [np.float64, np.float32]


def poisson_toy(seed=1, n_blocks=40, m=3, p=3, n=12):
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 0.3, (n_blocks, n, p))
    C = rng.normal(0, 0.3, (n_blocks, n, m))
    theta = np.array([0.2, -0.1, 0.3])[:p]
    nu = rng.normal(0, 0.2, (n_blocks, m))
    mu = 20.0 * np.exp(np.einsum("bnp,p->bn", A, theta) + np.einsum("bnm,bm->bn", C, nu))
    k = rng.poisson(mu).astype(np.float64)

    def fn(th, v):
        import jax.numpy as jnp
        dt = th.dtype
        eta = jnp.einsum("bnp,p->bn", jnp.asarray(A, dt), th) + jnp.einsum("bnm,bm->bn", jnp.asarray(C, dt), v)
        mu = 20.0 * jnp.exp(eta)
        return jnp.sum(mu - jnp.asarray(k, dt) * jnp.log(mu), axis=1)          # per-block terms [B]

    return fn, theta, nu


def _dense_newton(fn, theta0, nu0, iters=40):
    import jax
    import jax.numpy as jnp
    p = theta0.size
    Bn, m = nu0.shape

    def flat(x):
        return jnp.sum(fn(x[:p], x[p:].reshape(Bn, m)))

    x = jnp.asarray(np.r_[theta0, nu0.ravel()])
    g, h = jax.jit(jax.grad(flat)), jax.jit(jax.hessian(flat))
    for _ in range(iters):
        x = x - jnp.linalg.solve(h(x), g(x))
    H = np.asarray(h(x))
    return np.asarray(x[:p]), np.asarray(x[p:]).reshape(Bn, m), np.linalg.inv(H)[:p, :p]


@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
def test_block_terms_equal_the_dense_hessian(x64, dtype):
    fn, theta, nu = poisson_toy()
    rng = np.random.default_rng(5)
    th = theta + rng.normal(0, 0.05, theta.shape)
    v = nu + rng.normal(0, 0.05, nu.shape)
    bt = BL.block_terms(fn, th, v, dtype=dtype)
    H, g = bt.dense()
    scale = np.max(np.abs(H))
    tol = 1e-12 if dtype == np.float64 else 1e-4
    assert BL.check_block_terms(fn, th, v, dtype=dtype) <= tol * scale
    import jax
    import jax.numpy as jnp
    p = th.size
    x = jnp.asarray(np.r_[th, v.ravel()])
    gd = np.asarray(jax.grad(lambda x: jnp.sum(fn(x[:p], x[p:].reshape(v.shape))))(x))
    np.testing.assert_allclose(g, gd, rtol=0, atol=tol * np.max(np.abs(gd)) * 10)
    np.testing.assert_allclose(bt.nll, float(jnp.sum(fn(x[:p], x[p:].reshape(v.shape)))),
                               rtol=1e-12 if dtype == np.float64 else 1e-5)


def test_fit_equals_a_dense_newton_fit(x64):
    fn, theta, nu = poisson_toy(seed=2)
    terms, value = BL.jax_objective(fn)
    res = BL.fit_blocks(terms, value, np.zeros_like(theta), np.zeros_like(nu), tol=1e-14)
    assert res.converged, res.message
    th_d, nu_d, cov_d = _dense_newton(fn, np.zeros_like(theta), np.zeros_like(nu))
    # the block fit stops at a Newton decrement <= tol, the dense reference after 40 full steps: compare in units of
    # each parameter's error (a decrement of 1e-14 leaves offsets of order 1e-7 sigma)
    sig_t = np.sqrt(np.diag(cov_d))
    sig_n = np.sqrt(np.einsum("bii->bi", res.cov_blocks))
    assert np.max(np.abs(res.theta - th_d) / sig_t) < 1e-6
    assert np.max(np.abs(res.nu - nu_d) / sig_n) < 1e-6
    np.testing.assert_allclose(res.cov, cov_d, rtol=1e-6, atol=1e-14)
    # the block covariances are the diagonal blocks of the dense inverse
    import jax
    import jax.numpy as jnp
    p, (Bn, m) = theta.size, nu.shape
    x = jnp.asarray(np.r_[res.theta, res.nu.ravel()])
    Hinv = np.linalg.inv(np.asarray(jax.hessian(lambda x: jnp.sum(fn(x[:p], x[p:].reshape(Bn, m))))(x)))
    for b in (0, 7, Bn - 1):
        sl = slice(p + b * m, p + (b + 1) * m)
        np.testing.assert_allclose(res.cov_blocks[b], Hinv[sl, sl], rtol=1e-8, atol=1e-14)  # same point


def test_linear_gaussian_fit_is_the_least_squares_solution(x64):
    """Gauss-Newton is exact on a linear model: one accepted step, the normal-equation solution and its covariance."""
    rng = np.random.default_rng(3)
    Bn, n, p, m = 25, 8, 2, 2
    A = rng.normal(size=(Bn, n, p))
    C = rng.normal(size=(Bn, n, m))
    y = rng.normal(size=(Bn, n))

    def fn(th, v):
        import jax.numpy as jnp
        r = jnp.einsum("bnp,p->bn", jnp.asarray(A), th) + jnp.einsum("bnm,bm->bn", jnp.asarray(C), v) - jnp.asarray(y)
        return 0.5 * jnp.sum(r * r)

    X = np.zeros((Bn * n, p + Bn * m))
    X[:, :p] = A.reshape(-1, p)
    for b in range(Bn):
        X[b * n:(b + 1) * n, p + b * m:p + (b + 1) * m] = C[b]
    sol = np.linalg.lstsq(X, y.ravel(), rcond=None)[0]
    cov = np.linalg.inv(X.T @ X)
    terms, value = BL.jax_objective(fn)
    res = BL.fit_blocks(terms, value, np.ones(p), np.ones((Bn, m)), damping=0.0)
    assert res.converged and res.iterations <= 2
    np.testing.assert_allclose(res.theta, sol[:p], atol=1e-10)
    np.testing.assert_allclose(res.nu.ravel(), sol[p:], atol=1e-10)
    np.testing.assert_allclose(res.cov, cov[:p, :p], rtol=1e-10)


def test_held_parameters_and_nuisances_stay_bit_for_bit(x64):
    fn, theta, nu = poisson_toy(seed=4)
    terms, value = BL.jax_objective(fn)
    th0 = np.array([0.05, -0.2, 0.1])
    nu0 = np.full(nu.shape, 0.03)
    held = np.zeros(nu.shape, bool)
    held[::5, 1] = True
    res = BL.fit_blocks(terms, value, th0, nu0, fixed=[1], fixed_blocks=held)
    assert res.converged, res.message
    assert res.theta[1] == th0[1]
    assert np.all(res.nu[held] == nu0[held])
    assert np.all(res.nu[~held] != nu0[~held])
    assert np.all(res.cov[1] == 0) and np.all(res.cov[:, 1] == 0)
    assert np.all(res.cov_blocks[held.nonzero()[0], held.nonzero()[1], :] == 0)
    # the free parameters are at the minimum of the held problem: gradient zero there
    bt = terms(res.theta, res.nu)
    assert np.max(np.abs(bt.g_t[[0, 2]])) < 1e-6 and np.max(np.abs(bt.g_n[~held])) < 1e-6


def test_float32_fit_agrees_with_float64(x64):
    fn, theta, nu = poisson_toy(seed=6)
    out = {}
    for dt in DTYPES:
        terms, value = BL.jax_objective(fn, dtype=dt)
        out[dt] = BL.fit_blocks(terms, value, np.zeros_like(theta), np.zeros_like(nu),
                                value_noise=1e-4 if dt == np.float32 else 0.0)
    r64, r32 = out[np.float64], out[np.float32]
    assert r64.converged and r32.converged, (r64.message, r32.message)
    sig = np.sqrt(np.diag(r64.cov))
    assert np.all(np.abs(r32.theta - r64.theta) < 0.02 * sig)
    np.testing.assert_allclose(np.sqrt(np.diag(r32.cov)), sig, rtol=1e-3)


def test_a_non_finite_region_is_stepped_around(x64):
    """The NLL is +inf beyond an edge in theta[0] (a physical edge) placed between the optimum and where the first
    undamped Newton step from the start lands: that trial is rejected and the damping raised, and the fit converges to
    the same point as without the edge (the optimum is inside)."""
    import jax.numpy as jnp
    fn, theta, nu = poisson_toy(seed=7)
    terms, value = BL.jax_objective(fn)
    ref = BL.fit_blocks(terms, value, np.zeros_like(theta), np.zeros_like(nu))
    opt = ref.theta[0]
    free, nfree = np.ones(theta.size, bool), np.ones(nu.shape, bool)
    for s0 in (-1.5, -3.0, 1.5, 3.0, -0.75, 0.75):
        start = np.array([s0, 0.0, 0.0])
        dt, _, _ = BL._schur_step(terms(start, np.zeros_like(nu)), free, nfree, 0.0)
        land = s0 + dt[0]
        if (land - opt) * (s0 - opt) < 0 and abs(land - opt) > 0.02:
            break
    else:
        pytest.skip("no start whose first Newton step overshoots the optimum")
    edge = 0.5 * (opt + land)
    side = np.sign(land - opt)                      # +1: infinite above the edge, -1: below

    def edged(th, v):
        return jnp.where(side * (th[0] - edge) > 0, jnp.inf, jnp.sum(fn(th, v)))

    terms_e, value_e = BL.jax_objective(edged)
    res = BL.fit_blocks(terms_e, value_e, start, np.zeros_like(nu), damping=0.0)
    assert res.converged, res.message
    assert res.rejected_steps > 0
    np.testing.assert_allclose(res.theta, ref.theta, atol=1e-8)


def split_toy(seed=4, n_blocks=30, m=2, p=3, n=10, curl=0.4):
    """Poisson counts with log expectation ``z = inner(theta, nu)``: linear in (theta, nu) at ``curl=0``, curved
    otherwise; ``outer`` adds a Gaussian prior on the nuisances, direct theta and theta-nu terms and a z-nu term (so
    that every piece of the outer Hessian is non-zero)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 0.3, (n_blocks, n, p))
    C = rng.normal(0, 0.3, (n_blocks, n, m))
    E = rng.normal(0, 0.8, (n_blocks, n, p))
    F = rng.normal(0, 0.8, (n_blocks, n, m))
    theta = np.array([0.2, -0.1, 0.3])[:p]
    nu = rng.normal(0, 0.2, (n_blocks, m))

    def inner(th, v):
        import jax.numpy as jnp
        dt = th.dtype
        lin = jnp.einsum("bnp,p->bn", jnp.asarray(A, dt), th) + jnp.einsum("bnm,bm->bn", jnp.asarray(C, dt), v)
        arg = jnp.einsum("bnp,p->bn", jnp.asarray(E, dt), th) + jnp.einsum("bnm,bm->bn", jnp.asarray(F, dt), v)
        return lin + curl * jnp.sin(arg)

    lin = np.einsum("bnp,p->bn", A, theta) + np.einsum("bnm,bm->bn", C, nu)
    z = lin + curl * np.sin(np.einsum("bnp,p->bn", E, theta) + np.einsum("bnm,bm->bn", F, nu))
    k = rng.poisson(20.0 * np.exp(z + theta[0] + 0.3 * theta[1] * nu[:, :1])).astype(np.float64)

    def outer(z, th, v):
        import jax.numpy as jnp
        dt = z.dtype
        eta = z + th[0] + 0.3 * th[1] * v[:, :1]               # a direct theta-nu coupling outside inner
        prior = 0.5 * jnp.sum(v * v, axis=1) / 0.3 ** 2 + 0.2 * v[:, 0] * jnp.sum(z, axis=1) / z.shape[1]
        return jnp.sum(20.0 * jnp.exp(eta) - jnp.asarray(k, dt) * eta, axis=1) + prior

    def fn(th, v):
        return outer(inner(th, v), th, v)

    return inner, outer, fn, theta, nu


@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
def test_gauss_newton_equals_the_hessian_for_a_linear_inner(x64, dtype):
    inner, outer, fn, theta, nu = split_toy(curl=0.0)
    rng = np.random.default_rng(6)
    th = theta + rng.normal(0, 0.05, theta.shape)
    v = nu + rng.normal(0, 0.05, nu.shape)
    gn = BL.gauss_newton_terms(inner, outer, th, v, dtype=dtype)
    ex = BL.block_terms(fn, th, v, dtype=dtype)
    tol = 1e-12 if dtype == np.float64 else 1e-4
    (Hg, gg), (He, ge) = gn.dense(), ex.dense()
    np.testing.assert_allclose(Hg, He, rtol=0, atol=tol * np.max(np.abs(He)))
    np.testing.assert_allclose(gg, ge, rtol=0, atol=10 * tol * np.max(np.abs(ge)))
    np.testing.assert_allclose(gn.nll, ex.nll, rtol=1e-12 if dtype == np.float64 else 1e-6)


@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
def test_gauss_newton_is_the_outer_hessian_through_the_inner_jacobian(x64, dtype):
    """A^T H_o A against the dense jacfwd/hessian construction; the gradient is the exact one; the matrix differs
    from the Hessian by the dropped curvature of the inner map."""
    import jax
    import jax.numpy as jnp
    inner, outer, fn, theta, nu = split_toy()
    p, (Bn, m) = theta.size, nu.shape
    gn = BL.gauss_newton_terms(inner, outer, theta, nu, dtype=dtype)
    Hg, gg = gn.dense()

    x = jnp.asarray(np.r_[theta, nu.ravel()])
    nz = Bn * np.asarray(inner(jnp.asarray(theta), jnp.asarray(nu))).shape[1]

    def lift(x):                                  # (theta, nu) -> (z, theta, nu), flattened block-major
        th, v = x[:p], x[p:].reshape(Bn, m)
        return jnp.r_[inner(th, v).ravel(), x]

    def flat_outer(y):
        z, th, v = y[:nz].reshape(Bn, -1), y[nz:nz + p], y[nz + p:].reshape(Bn, m)
        return jnp.sum(outer(z, th, v))

    def flat(x):
        return jnp.sum(fn(x[:p], x[p:].reshape(Bn, m)))

    with BL.B.highest_precision():
        A = np.asarray(jax.jacfwd(lift)(x))
        Ho = np.asarray(jax.hessian(flat_outer)(lift(x)))
        H_ref = A.T @ Ho @ A
        g_ref = np.asarray(jax.grad(flat)(x))
        H_ex = np.asarray(jax.hessian(flat)(x))
    tol = 1e-12 if dtype == np.float64 else 1e-4
    np.testing.assert_allclose(Hg, H_ref, rtol=0, atol=tol * np.max(np.abs(H_ref)))
    np.testing.assert_allclose(gg, g_ref, rtol=0, atol=10 * tol * np.max(np.abs(g_ref)))
    assert np.max(np.abs(H_ex - H_ref)) > 1e-3 * np.max(np.abs(H_ref))


def test_gauss_newton_fit_reaches_the_newton_optimum(x64):
    """The same stationary point as the exact-Hessian fit (the gradient is exact), float32 within its noise."""
    inner, outer, fn, theta, nu = split_toy()
    start, nu0 = np.zeros_like(theta), np.zeros_like(nu)
    ref = BL.fit_blocks(*BL.jax_objective(fn), start, nu0)
    assert ref.converged, ref.message
    res = BL.fit_blocks(*BL.gauss_newton_objective(inner, outer), start, nu0)
    assert res.converged, res.message
    np.testing.assert_allclose(res.theta, ref.theta, atol=1e-6)
    np.testing.assert_allclose(res.nu, ref.nu, atol=1e-6)
    sig = np.sqrt(np.diag(res.cov))
    np.testing.assert_allclose(sig, np.sqrt(np.diag(ref.cov)), rtol=0.1)
    r32 = BL.fit_blocks(*BL.gauss_newton_objective(inner, outer, dtype=np.float32), start, nu0, value_noise=1e-3)
    assert r32.converged, r32.message
    assert np.all(np.abs(r32.theta - res.theta) < 0.05 * sig)


def test_exports():
    assert fit.fit_blocks is BL.fit_blocks and fit.block_terms is BL.block_terms
    assert fit.gauss_newton_terms is BL.gauss_newton_terms
    assert fit.gauss_newton_objective is BL.gauss_newton_objective
