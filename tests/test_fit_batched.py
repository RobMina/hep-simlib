"""hepsimlib.fit.batched: many bounded least-squares fits at once (JAX), float32 and float64."""
import numpy as np
import pytest

from hepsimlib.fit import batched as B

DTYPES = (np.float32, np.float64)


def gumbel_model(t, y):
    """Residuals and model Jacobian of A exp(-z - exp(-z)), z = (t - mu) / b, for p = (A, mu, b) [K, 3]."""
    import jax.numpy as jnp

    def model(p):
        A, mu, b = p[:, 0:1], p[:, 1:2], p[:, 2:3]
        z = (t - mu) / b
        ez = jnp.exp(-z)
        g = jnp.exp(-z - ez)
        f = A * g
        dfdz = f * (ez - 1.0)
        return y - f, jnp.stack([g, dfdz * (-1.0 / b), dfdz * (-z / b)], -1)
    return model


def problem(dtype, K=6, N=24, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    truth = np.stack([rng.uniform(50, 100, K), rng.uniform(-2, 2, K), rng.uniform(1.5, 3.0, K)], 1)
    t = np.tile(np.linspace(-6, 14, N), (K, 1))
    z = (t - truth[:, 1:2]) / truth[:, 2:3]
    y = truth[:, 0:1] * np.exp(-z - np.exp(-z)) + noise * rng.standard_normal((K, N))
    p0 = truth * np.array([0.8, 1.0, 1.2]) + np.array([0.0, 0.7, 0.0])
    lo = np.stack([truth[:, 0] * 0.3, truth[:, 1] - 5, np.full(K, 0.5)], 1)
    hi = np.stack([truth[:, 0] * 3.0, truth[:, 1] + 5, np.full(K, 8.0)], 1)
    return [a.astype(dtype) for a in (t, y, p0, lo, hi, truth)]


def test_sine_map_round_trip(x64):
    import jax.numpy as jnp
    lo, hi = jnp.array([[0.0, -1.0]]), jnp.array([[2.0, 3.0]])
    p = jnp.array([[0.5, 2.9]])
    np.testing.assert_allclose(np.asarray(B.to_external(B.to_internal(p, lo, hi), lo, hi)), np.asarray(p), atol=1e-12)
    np.testing.assert_allclose(np.asarray(B.to_external(B.to_internal(hi + 1, lo, hi), lo, hi)), np.asarray(hi))


@pytest.mark.parametrize("dtype", DTYPES)
def test_recovers_noise_free_parameters(x64, dtype):
    import jax.numpy as jnp
    t, y, p0, lo, hi, truth = problem(dtype)
    w = np.ones_like(y)
    fit = x64.jit(lambda *a: B.bounded_lm_jax(gumbel_model(a[0], a[1]), *a[2:5], weights=a[5], lm_iterations=40,
                                               gn_iterations=8))(*(jnp.asarray(a) for a in (t, y, p0, lo, hi, w)))
    assert fit.params.dtype == dtype and fit.chi2.dtype == dtype
    rtol = 1e-3 if dtype == np.float32 else 1e-8
    np.testing.assert_allclose(np.asarray(fit.params), truth, rtol=rtol, atol=rtol)
    assert np.all(np.asarray(fit.converged)) and np.all(np.asarray(fit.hess_ok))
    assert np.all(np.asarray(fit.params) >= lo) and np.all(np.asarray(fit.params) <= hi)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rows_are_independent_and_zero_weights_mask(x64, dtype):
    import jax.numpy as jnp
    t, y, p0, lo, hi, _ = problem(dtype, noise=0.5, seed=1)
    w = np.ones_like(y)

    def run(t, y, p0, lo, hi, w):
        return B.bounded_lm_jax(gumbel_model(jnp.asarray(t), jnp.asarray(y)), jnp.asarray(p0), jnp.asarray(lo),
                                jnp.asarray(hi), weights=jnp.asarray(w), lm_iterations=30, gn_iterations=4)
    full = run(t, y, p0, lo, hi, w)
    part = run(t[:2], y[:2], p0[:2], lo[:2], hi[:2], w[:2])
    tol = 1e-4 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(np.asarray(part.params), np.asarray(full.params)[:2], rtol=tol, atol=tol)
    padded = run(np.pad(t, ((0, 0), (0, 5)), constant_values=99.0), np.pad(y, ((0, 0), (0, 5)), constant_values=1e3),
                 p0, lo, hi, np.pad(w, ((0, 0), (0, 5))))
    np.testing.assert_allclose(np.asarray(padded.params), np.asarray(full.params), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(padded.chi2), np.asarray(full.chi2), rtol=tol, atol=tol)


def test_flat_direction_fails_the_hessian_check(x64):
    import jax.numpy as jnp
    t, y, p0, lo, hi, _ = problem(np.float64, K=2)

    def model(p):                       # the third parameter does not enter the model
        r, J = gumbel_model(jnp.asarray(t), jnp.asarray(y))(p.at[:, 2].set(2.0))
        return r, J.at[..., 2].set(0.0)
    fit = B.bounded_lm_jax(model, jnp.asarray(p0), jnp.asarray(lo), jnp.asarray(hi), lm_iterations=10,
                           gn_iterations=2)
    assert not np.any(np.asarray(fit.hess_ok))
    assert B.tiny_of(np.float64) == 1e-300 and B.tiny_of(np.float32) == float(np.finfo(np.float32).tiny)


@pytest.mark.parametrize("dtype", DTYPES)
def test_vmap_and_bound_dtype_cast(x64, dtype):
    import jax.numpy as jnp
    t, y, p0, lo, hi, _ = problem(dtype, K=4, noise=0.5, seed=2)

    def one(t, y, p0, lo, hi):
        return B.bounded_lm_jax(gumbel_model(t, y), p0, lo, hi, lm_iterations=20, gn_iterations=4)
    direct = one(*(jnp.asarray(a) for a in (t, y, p0, lo, hi)))
    split = x64.vmap(one)(*(jnp.asarray(a).reshape(2, 2, -1) for a in (t, y, p0, lo, hi)))
    tol = 1e-4 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(np.asarray(split.params).reshape(4, 3), np.asarray(direct.params), rtol=tol, atol=tol)
    wide = B.bounded_lm_jax(gumbel_model(jnp.asarray(t), jnp.asarray(y)), jnp.asarray(p0), lo.astype(np.float64),
                            hi.astype(np.float64), weights=np.ones(y.shape), lm_iterations=20, gn_iterations=4)
    assert wide.params.dtype == dtype and wide.chi2.dtype == dtype
