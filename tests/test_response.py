"""hepsimlib.response: inverse CDFs, Gaussian copula, pools and knob interpolation; NumPy and JAX twins."""
import numpy as np
import pytest

from hepsimlib import response as R

DTYPES = (np.float32, np.float64)


def test_qnodes_are_tail_dense_and_cover_zero_to_one():
    q = R.qnodes(9)
    assert q[0] == 0 and q[-1] == 1 and np.all(np.diff(q) > 0)
    assert np.diff(q)[0] < np.diff(q)[4]                        # denser at the ends than in the middle
    np.testing.assert_allclose(q + q[::-1], 1, atol=1e-15)


def test_icdf_inverts_a_known_sample():
    rng = np.random.default_rng(1)
    v = rng.normal(size=200_000)
    from scipy.special import ndtri
    q = R.qnodes(65)
    inner = (q > 0.01) & (q < 0.99)
    np.testing.assert_allclose(R.icdf(v, 65)[inner], ndtri(q[inner]), atol=0.02)
    t = R.icdf([3.0, 1.0, 2.0], 5)
    assert t[0] == 1.0 and t[-1] == 3.0 and np.all(np.diff(t) >= 0)


@pytest.mark.parametrize("u", [0.0, 1e-9, 0.25, 0.5, 0.75, 1 - 1e-9, 1.0])
def test_sample_inverts_qnodes(u):
    table = np.linspace(-1.0, 1.0, 17)[None]                     # one row; value = linear in the node index
    got = R.sample(table, (np.zeros(1, np.int64),), np.array([u]))
    f = np.clip(R.node(np.array([u]), 17), 0, 17 - R.TOP)
    np.testing.assert_allclose(got, -1 + 2 * f / 16, atol=1e-12)
    for k, p in enumerate(R.qnodes(17)[1:-1], 1):               # the nodes themselves come back exactly (up to rounding)
        assert R.sample(table, (np.zeros(1, np.int64),), np.array([p]))[0] == pytest.approx(table[0, k], abs=1e-9)


def test_copula_recovers_a_rank_correlation():
    rng = np.random.default_rng(2)
    c = np.array([[1.0, 0.8, -0.3], [0.8, 1.0, 0.0], [-0.3, 0.0, 1.0]])
    z = rng.multivariate_normal(np.zeros(3), c, 100_000)
    rows = np.column_stack([np.exp(z[:, 0]), z[:, 1] ** 3, z[:, 2]])   # monotone transforms keep the copula
    L = R.copula(rows)
    np.testing.assert_allclose(L @ L.T, c + 1e-6 * np.eye(3), atol=0.01)
    np.testing.assert_array_equal(R.copula(rows[:2]), np.eye(3))
    const = R.copula(np.column_stack([rows[:, 0], np.ones(len(rows))]))
    assert np.isfinite(const).all()


def test_widen_picks_the_first_wide_enough_selection():
    sel = [np.array([1, 0, 0, 0], bool), np.array([1, 1, 0, 0], bool), np.ones(4, bool)]
    assert R.widen(sel, 1) == 0 and R.widen(sel, 2) == 1 and R.widen(sel, 3) == 2 and R.widen(sel, 9) == 2


def test_copula_draw_reproduces_marginals_and_correlation():
    rng = np.random.default_rng(3)
    c = np.array([[1.0, 0.6], [0.6, 1.0]])
    ref = rng.multivariate_normal(np.zeros(2), c, 50_000) * [2.0, 0.5] + [1.0, -1.0]
    tables = np.stack([R.icdf(ref[:, k]) for k in range(2)])[:, None]   # [K, 1 bin, NQ]
    L = R.copula(ref)[None]
    n = 50_000
    uc = R.copula_uniforms(np.repeat(L, n, 0), rng.standard_normal((n, 2)))
    zero = np.zeros(n, np.int64)
    draw = np.stack([R.sample(tables[k], (zero,), uc[k]) for k in range(2)], 1)
    np.testing.assert_allclose(draw.mean(0), [1.0, -1.0], atol=0.03)
    np.testing.assert_allclose(draw.std(0), [2.0, 0.5], rtol=0.03)
    assert np.corrcoef(draw.T)[0, 1] == pytest.approx(0.6, abs=0.02)


def test_pool_pick_stays_in_its_bin():
    idx = np.array([5, 6, 7, 1, 2], np.int32)
    start, count = np.array([0, 3, 5]), np.array([3, 2, 0])
    u = np.array([0.0, 0.99, 0.5, 0.999999, 0.3])
    bins = np.array([0, 0, 1, 1, 2])
    got = R.pool_pick(start[bins], count[bins], idx, u)
    assert got.tolist() == [5, 7, 2, 2, 2]                        # an empty bin gets the clamped slot


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_twins_agree_with_numpy(x64, dtype):
    import jax.numpy as jnp
    rng = np.random.default_rng(4)
    n, K, nb, nq = 4000, 3, 5, 33
    table = np.sort(rng.normal(size=(K, nb, nq)), axis=-1).astype(dtype)
    chol = np.stack([R.copula(rng.normal(size=(200, K)) @ rng.normal(size=(K, K))) for _ in range(nb)]).astype(dtype)
    b = rng.integers(0, nb, n)
    normals = rng.standard_normal((n, K)).astype(dtype)
    uc = R.copula_uniforms(chol[b], normals)
    ucj = R.copula_uniforms_jax(jnp.asarray(chol)[jnp.asarray(b)], jnp.asarray(normals))
    assert ucj.dtype == dtype
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(np.asarray(ucj), uc.astype(dtype), atol=tol)
    u = rng.random(n).astype(dtype)
    kk = np.arange(K)[:, None]
    want = R.sample(table, (kk, b[None]), u[None])
    got = R.sample_jax(jnp.asarray(table), (jnp.asarray(kk), jnp.asarray(b)[None]), jnp.asarray(u)[None])
    assert got.dtype == dtype and got.shape == (K, n)
    np.testing.assert_allclose(np.asarray(got), want, atol=tol * 10)
    i, w = R.interp_index(u, nq)
    ij, wj = R.interp_index_jax(jnp.asarray(u), nq)
    assert ij.dtype == jnp.int32 and wj.dtype == dtype
    np.testing.assert_array_equal(np.asarray(ij), i)
    idx = rng.integers(0, 50, 60).astype(np.int32)
    start = np.array([0, 10, 25, 60, 60]); count = np.array([10, 15, 35, 0, 0])
    np.testing.assert_array_equal(np.asarray(R.pool_pick_jax(jnp.asarray(start[b]), jnp.asarray(count[b]),
                                                             jnp.asarray(idx), jnp.asarray(u))),
                                  R.pool_pick(start[b], count[b], idx, u))


def _table(rng, pools=True, nb=(2, 3)):
    t = {"edges": np.arange(4.0), "eff": rng.random(nb), "icdf_a": np.sort(rng.normal(size=(*nb, 9)), -1),
         "level": rng.integers(0, 3, nb).astype(np.int8), "tag": np.array("x")}
    if pools:
        counts = rng.integers(0, 6, nb)
        t["pool_res"] = rng.normal(size=(int(counts.sum()) + 3, 2))
        t["pool_flag"] = rng.random(len(t["pool_res"])) < 0.5
        t["pool_count"] = counts
        t["pool_start"] = np.concatenate([[0], np.cumsum(counts.ravel())[:-1]]).reshape(nb)
        t["pool_idx"] = rng.permutation(len(t["pool_res"]))[:counts.sum()].astype(np.int32)
    return t


def _interp(lo, hi, w):
    return R.interpolate(lo, hi, w, linear=("eff", "icdf_a", "missing"), same=("edges",), maximum=("level",),
                         drop=("tag",), rows=("pool_res", "pool_flag"))


def test_interpolate_ends_and_mixture():
    rng = np.random.default_rng(5)
    lo, hi = _table(rng), _table(rng)
    at0, at1 = _interp(lo, hi, 0.0), _interp(lo, hi, 1.0)
    np.testing.assert_array_equal(at0["eff"], lo["eff"])
    np.testing.assert_array_equal(at1["icdf_a"], hi["icdf_a"])
    assert "tag" not in at0 and np.array_equal(at0["level"], np.maximum(lo["level"], hi["level"]))
    na = len(lo["pool_res"])
    mid = _interp(lo, hi, 0.5)
    assert len(mid["pool_res"]) == na + len(hi["pool_res"]) and len(mid["pool_flag"]) == len(mid["pool_res"])
    for i, j in np.ndindex(lo["pool_count"].shape):
        n = lo["pool_count"][i, j] + hi["pool_count"][i, j]
        rows = mid["pool_idx"][mid["pool_start"][i, j]:mid["pool_start"][i, j] + mid["pool_count"][i, j]]
        assert len(rows) == n and np.all(np.diff(rows) >= 0)
        if lo["pool_count"][i, j] and hi["pool_count"][i, j]:
            assert (rows >= na).sum() == round(0.5 * n)
    for t, side in ((at0, "lo"), (at1, "hi")):                    # the end points keep one side where both exist
        for i, j in np.ndindex(lo["pool_count"].shape):
            if lo["pool_count"][i, j] and hi["pool_count"][i, j]:
                rows = t["pool_idx"][t["pool_start"][i, j]:t["pool_start"][i, j] + t["pool_count"][i, j]]
                assert np.all(rows < na) if side == "lo" else np.all(rows >= na)
    again = _interp(lo, hi, 0.5)                                  # fixed seed: reproducible
    np.testing.assert_array_equal(again["pool_idx"], mid["pool_idx"])


def test_interpolate_refusals():
    rng = np.random.default_rng(6)
    lo, hi = _table(rng), _table(rng)
    with pytest.raises(ValueError, match="w must be"):
        _interp(lo, hi, 1.5)
    other = dict(hi, edges=np.arange(5.0))
    with pytest.raises(ValueError, match="edges"):
        _interp(lo, other, 0.5)
    with pytest.raises(ValueError, match="pool kind"):
        _interp(lo, _table(rng, pools=False), 0.5)
    plain = _interp(_table(rng, pools=False), _table(rng, pools=False), 0.3)
    assert "pool_res" not in plain


def test_at_knob():
    rng = np.random.default_rng(7)
    lo, hi = _table(rng, pools=False), _table(rng, pools=False)
    grid = {0.8: lo, 1.2: hi}
    assert R.at_knob(grid, 0.8, _interp) is lo and R.at_knob(grid, 1.2, _interp) is hi
    mid = R.at_knob(grid, 1.0, _interp)
    np.testing.assert_allclose(mid["eff"], 0.5 * (lo["eff"] + hi["eff"]))
    with pytest.raises(ValueError, match="outside the grid"):
        R.at_knob(grid, 1.3, _interp)
