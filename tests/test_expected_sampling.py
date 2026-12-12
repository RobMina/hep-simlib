"""hepsimlib.expected.sampling: the bin of supplied uniforms in rows of tabulated CDFs."""
import numpy as np
import pytest

from hepsimlib.expected import sampling as S


def table(R=4, T=37, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    pdf = rng.random((R, T)) * (rng.random((R, T)) > 0.3)          # empty bins make equal CDF values
    pdf[:, -1] += 0.1
    cdf = np.cumsum(pdf, 1)
    return (cdf / cdf[:, -1:]).astype(dtype)


@pytest.mark.parametrize("T", [1, 2, 7, 8, 37, 64])
def test_matches_left_searchsorted(T):
    cdf = table(T=T)
    rng = np.random.default_rng(T)
    row = rng.integers(0, len(cdf), 500)
    u = np.concatenate([rng.random(496), [0.0, 1.0, cdf[0, 0], 1.5]]).astype(np.float32)
    row[-4:] = 0
    want = np.array([np.searchsorted(cdf[r], x, side="left") for r, x in zip(row, u)])
    got = S.cdf_bin(cdf, row, u)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, want)
    assert got[-1] == T and got[-3] <= T - 1                            # above the last value: T


def test_broadcasts_rows_and_uniforms():
    cdf = table()
    got = S.cdf_bin(cdf, np.array([[0], [3]]), np.array([0.2, 0.5, 0.9], np.float32))
    assert got.shape == (2, 3)
    np.testing.assert_array_equal(got[1], [np.searchsorted(cdf[3], x, side="left") for x in (0.2, 0.5, 0.9)])


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_jax_twin_matches(x64, dtype):
    import jax.numpy as jnp
    cdf = table(T=50, dtype=dtype)
    rng = np.random.default_rng(3)
    row, u = rng.integers(0, 4, 1000), rng.random(1000).astype(dtype)
    got = x64.jit(S.cdf_bin_jax)(jnp.asarray(cdf), jnp.asarray(row), jnp.asarray(u))
    assert got.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(got), S.cdf_bin(cdf, row, u))
    batched = x64.vmap(lambda r, x: S.cdf_bin_jax(jnp.asarray(cdf), r, x))(jnp.asarray(row).reshape(10, 100),
                                                                        jnp.asarray(u).reshape(10, 100))
    np.testing.assert_array_equal(np.asarray(batched).ravel(), S.cdf_bin(cdf, row, u))


def test_python_scalar_uniform_compares_in_the_table_dtype(x64):
    import jax.numpy as jnp
    cdf = np.array([[0.3, 1.0]], np.float32)
    u = float(np.float32(0.3)) + 1e-9                  # above the float32 0.3 in float64, equal to it in float32
    assert S.cdf_bin(cdf, 0, u) == int(S.cdf_bin_jax(jnp.asarray(cdf), 0, u)) == 0
