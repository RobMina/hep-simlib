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


@pytest.mark.parametrize("dtype", DTYPES)
def test_top_uniform_draws_the_last_node(dtype):
    """u = 1 (float32 ndtr returns it for z above ~5.4): nq - TOP rounds to nq - 1 in float32, so i is capped."""
    nq = 129
    table = np.sort(np.random.default_rng(8).normal(size=(2, nq)), -1).astype(dtype)
    u = np.ones(2, dtype)
    i, w = R.interp_index(u, nq)
    assert np.all(i <= nq - 2)
    _assert_top(R.sample(table, (np.arange(2),), u), table, dtype)
    assert np.all(R.sample(table, (np.arange(2),), np.zeros(2, dtype)) == table[:, 0])


def _assert_top(got, table, dtype):
    """float32: exactly the last node; float64 (unchanged path): within 1e-6 of the last step below it."""
    if dtype == np.float32:
        np.testing.assert_array_equal(got, table[:, -1])
    else:
        np.testing.assert_allclose(got, table[:, -1], atol=1e-6 * np.abs(table[:, -1] - table[:, -2]).max(), rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_top_uniform_draws_the_last_node_jax(x64, dtype):
    import jax.numpy as jnp
    nq = 129
    table = np.sort(np.random.default_rng(8).normal(size=(2, nq)), -1).astype(dtype)
    i, w = R.interp_index_jax(jnp.ones(2, dtype), nq)
    assert int(i.max()) == nq - 2
    got = R.sample_jax(jnp.asarray(table), (jnp.arange(2),), jnp.ones(2, dtype))
    _assert_top(np.asarray(got), table, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_twins_under_jit_and_vmap(x64, dtype):
    jax = x64
    import jax.numpy as jnp
    rng = np.random.default_rng(9)
    n, K, nb, nq = 64, 2, 3, 17
    table = jnp.asarray(np.sort(rng.normal(size=(K, nb, nq)), -1).astype(dtype))
    chol = jnp.asarray(np.stack([R.copula(rng.normal(size=(50, K))) for _ in range(nb)]).astype(dtype))
    b = jnp.asarray(rng.integers(0, nb, n))
    normals = jnp.asarray(rng.standard_normal((n, K)).astype(dtype))
    kk = jnp.arange(K)[:, None]

    def draw(normals, b):
        uc = R.copula_uniforms_jax(chol[b], normals)
        return R.sample_jax(table, (kk, b[None]), uc)

    eager = draw(normals, b)
    tol = 1e-5 if dtype == np.float32 else 1e-12      # jit may rewrite divides and contract multiply-adds
    np.testing.assert_allclose(np.asarray(jax.jit(draw)(normals, b)), np.asarray(eager), atol=tol)
    batched = jax.vmap(draw)(normals.reshape(4, n // 4, K), b.reshape(4, n // 4))
    assert batched.dtype == dtype
    np.testing.assert_allclose(np.asarray(batched).transpose(1, 0, 2).reshape(K, n), np.asarray(eager),
                               atol=tol)
    idx = jnp.asarray(rng.integers(0, 20, 30).astype(np.int32))
    start, count, u = jnp.asarray([0, 10, 30]), jnp.asarray([10, 20, 0]), jnp.asarray(rng.random(n).astype(dtype))
    pick = jax.jit(R.pool_pick_jax)(start[b], count[b], idx, u)
    np.testing.assert_array_equal(np.asarray(pick), np.asarray(R.pool_pick_jax(start[b], count[b], idx, u)))


def test_mix_pools_empty_lo_bin_and_no_bins():
    lo = {"pool_res": np.zeros((2, 1)), "pool_idx": np.array([0, 1], np.int32), "pool_start": np.array([0, 2]),
          "pool_count": np.array([2, 0])}
    hi = {"pool_res": np.ones((3, 1)), "pool_idx": np.array([0, 1, 2], np.int32), "pool_start": np.array([0, 1]),
          "pool_count": np.array([1, 2])}
    out = R.mix_pools(lo, hi, 0.0, np.random.default_rng(0))
    assert out["pool_start"].tolist() == [0, 3] and out["pool_count"].tolist() == [3, 2]
    assert np.all(out["pool_idx"][3:] >= 2)                       # the empty lo bin takes hi's rows even at w = 0
    empty = {"pool_res": np.zeros((0, 1)), "pool_idx": np.zeros(0, np.int32), "pool_start": np.zeros(0, np.int64),
             "pool_count": np.zeros(0, np.int64)}
    none = R.mix_pools(empty, empty, 0.5, np.random.default_rng(0))
    assert none["pool_idx"].dtype == np.int32 and len(none["pool_idx"]) == 0


def test_empty_inputs_are_refused():
    with pytest.raises(ValueError, match="selection"):
        R.widen([], 3)
    with pytest.raises(ValueError, match="at least one value"):
        R.icdf([])
    with pytest.raises(ValueError, match="non-empty grid"):
        R.at_knob({}, 1.0, None)


# ---- pool building and binned fractions -------------------------------------------------------------------------

def _loop_pools(key, edges, pool_max, seed):
    """A plain loop of the pool build (per-bin subsample, then empty bins borrow the nearest filled bin)."""
    nb = len(edges) - 1
    b = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, nb - 1)
    rng = np.random.default_rng(seed)
    start, count, idx = np.zeros(nb, np.int64), np.zeros(nb, np.int64), []
    for k in range(nb):
        rows = np.flatnonzero(b == k)
        if len(rows) > pool_max:
            rows = np.sort(rng.choice(rows, pool_max, replace=False))
        start[k], count[k] = sum(len(i) for i in idx), len(rows)
        idx.append(rows)
    empty = count == 0
    filled = np.flatnonzero(~empty)
    for k in np.flatnonzero(empty):
        j = filled[np.argmin(np.abs(filled - k))]
        start[k], count[k] = start[j], count[j]
    return start, count, np.concatenate(idx), empty


def test_nearest_filled_takes_the_lower_bin_on_a_tie():
    assert R.nearest_filled(np.array([False, True, False, True, False, False])).tolist() == [1, 1, 1, 3, 3, 3]
    with pytest.raises(ValueError, match="filled"):
        R.nearest_filled(np.zeros(3, bool))


@pytest.mark.parametrize("dtype", DTYPES)
def test_pool_bins_matches_a_loop_and_borrows(dtype):
    rng = np.random.default_rng(11)
    edges = np.geomspace(0.01, 300.0, 31)
    key = np.concatenate([rng.lognormal(0.0, 1.5, 3000), [1e-4, 1e4], rng.uniform(40, 41, 60)]).astype(dtype)
    key = key[(key < 0.5) | (key > 2.0)]                         # a gap of empty bins in the middle
    start, count, rows, empty = R.pool_bins(key, edges, 50, seed=3)
    want = _loop_pools(key, edges, 50, 3)
    for got, ref in zip((start, count, rows, empty), want):
        np.testing.assert_array_equal(got, ref)
        assert got.dtype == ref.dtype
    assert rows.dtype == np.int64 and empty.any() and np.all(count > 0) and np.all(count <= 50)
    nb = len(edges) - 1
    b = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, nb - 1)
    for k in np.flatnonzero(~empty):
        pool = rows[start[k]:start[k] + count[k]]
        assert np.all(np.diff(pool) > 0) and np.all(b[pool] == k)
        assert count[k] == min(50, np.sum(b == k))
    assert b[rows[start[0]]] == 0 and b[rows[start[-1]]] == nb - 1     # clipped to the end bins
    _, c2, r2, e2 = R.pool_bins(key, edges, 50, seed=3, borrow=False)
    np.testing.assert_array_equal(r2, rows)
    np.testing.assert_array_equal(e2, empty)
    assert np.all(c2[empty] == 0) and np.array_equal(c2[~empty], count[~empty])
    with pytest.raises(ValueError, match="every bin is empty"):
        R.pool_bins(np.zeros(0, dtype), edges, 50)


@pytest.mark.parametrize("dtype", DTYPES)
def test_binned_fraction(dtype):
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    x = np.array([-1.0, 0.5, 0.5, 0.5, 0.5, 3.5, 5.0, 9.0, 1.5]).astype(dtype)
    flags = np.array([1, 1, 1, 0, 0, 1, 1, 1, 0], bool)
    mask = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0], bool)
    frac, counts = R.binned_fraction(flags, x, edges, mask=mask, reference=0.8)
    assert counts.tolist() == [4, 0, 0, 1, 0] and frac.dtype == np.float64        # x = 5 and outside: not counted
    # bin 0: 0.5 / 0.8; bin 3: 1 / 0.8 capped at 1; the empty bin 1 takes bin 0, bins 2 and 4 take bin 3
    np.testing.assert_array_equal(frac, [0.5 / 0.8, 0.5 / 0.8, 1.0, 1.0, 1.0])
    raw, _ = R.binned_fraction(flags, x, edges, mask=mask, reference=0.8, cap=None)
    assert raw[3] == 1.0 / 0.8
    plain, n = R.binned_fraction(flags, x, edges)
    assert n.tolist() == [4, 1, 0, 1, 0]
    np.testing.assert_array_equal(plain, [0.5, 0.0, 0.0, 1.0, 1.0])      # bin 2: a tie, the lower bin's value
    with pytest.raises(ValueError, match="every bin is empty"):
        R.binned_fraction(flags, x + dtype(100), edges)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pool_pick_slot_without_idx(dtype):
    rng = np.random.default_rng(12)
    start, count = np.array([0, 3, 3, 9]), np.array([3, 6, 6, 1])
    b = rng.integers(0, 4, 500)
    u = np.concatenate([rng.random(497), [0.0, 1.0, 1 - 1e-7]]).astype(dtype)
    slot = R.pool_pick(start[b], count[b], None, u)
    assert np.all(slot >= start[b]) and np.all(slot < start[b] + count[b])
    np.testing.assert_array_equal(slot, R.pool_pick(start[b], count[b], np.arange(10), u))
    assert R.pool_pick(np.array([10]), np.array([0]), None, np.array([0.5], dtype)).tolist() == [10]  # not clamped


@pytest.mark.parametrize("dtype", DTYPES)
def test_pool_pick_slot_without_idx_jax(x64, dtype):
    import jax.numpy as jnp
    rng = np.random.default_rng(13)
    start, count = np.array([0, 3, 3, 9], np.int32), np.array([3, 6, 6, 1], np.int32)
    b = rng.integers(0, 4, 500)
    u = np.concatenate([rng.random(497), [0.0, 1.0, 1 - 1e-7]]).astype(dtype)
    slot = R.pool_pick_jax(jnp.asarray(start)[b], jnp.asarray(count)[b], None, jnp.asarray(u))
    assert slot.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(slot), R.pool_pick(start[b], count[b], None, u))
    cnt = jnp.asarray(count)[b]                                   # the plain pick of a table without empty pools
    plain = jnp.asarray(start)[b] + jnp.minimum((jnp.asarray(u) * cnt).astype(jnp.int32), cnt - 1)
    np.testing.assert_array_equal(np.asarray(slot), np.asarray(plain))


def test_binned_fraction_refuses_a_mask_of_another_shape():
    with pytest.raises(ValueError, match="shape"):
        R.binned_fraction(np.ones(4, bool), np.arange(4.), [0., 2., 4.], mask=np.ones(3, bool))
