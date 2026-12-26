"""hepsimlib.donors: cells, nearest occupied cells, draws, key pools, nearest donors and CSR gathers; NumPy vs JAX."""
from functools import partial

import numpy as np
import pytest

from hepsimlib import donors as D

DTYPES = (np.float32, np.float64)


# ---- reference implementations (plain loops) --------------------------------------------------------------------

def _key_pool_loop(rows, key, query, k):
    out = []
    for q in query:
        ranked = sorted(rows, key=lambda r: (abs(key[r] - q), r))[:k]
        out.append(sorted(ranked))
    return np.array(out, np.int64).reshape(len(query), k)


def _nearest_loop(d2, rows, k, u):
    """(row, d2) of pick min(floor(u m), m - 1) among the k nearest by (d2, row)."""
    m = min(k, len(rows))
    ranked = sorted(range(len(rows)), key=lambda j: (d2[j], rows[j]))[:m]
    j = ranked[min(int(u * m), m - 1)]
    return rows[j], d2[j]


# ---- cells ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_cell_index_closed_upper_edge(dtype):
    edges = np.array([0.0, 1.0, 2.5, 4.0], dtype)
    v = np.array([-0.5, 0.0, 0.999, 1.0, 2.5, 3.99, 4.0, 4.5], dtype)
    index, outside = D.cell_index(edges, v)
    np.testing.assert_array_equal(index, [0, 0, 0, 1, 2, 2, 2, 2])
    np.testing.assert_array_equal(outside, [True, False, False, False, False, False, False, True])   # 4.0 inside


@pytest.mark.parametrize("dtype", DTYPES)
def test_cell_index_jax_matches_numpy(x64, dtype):
    import jax.numpy as jnp
    rng = np.random.default_rng(1)
    edges = np.array([0.0, 50.0, 80.0, 95.0, 110.0], dtype)
    v = np.concatenate([rng.uniform(-10, 120, 500), edges, np.nextafter(edges, np.inf)]).astype(dtype)
    i_np, o_np = D.cell_index(edges, v)
    i_jx, o_jx = D.cell_index_jax(jnp.asarray(edges), jnp.asarray(v))
    np.testing.assert_array_equal(np.asarray(i_jx), i_np)
    np.testing.assert_array_equal(np.asarray(o_jx), o_np)


def _labels(rng, n=400):
    group = rng.integers(0, 3, n)
    group[group == 2] = 0                                     # group 2 stays empty
    cells = rng.integers(0, 4, (n, 2))
    return np.column_stack((group, cells))


def test_occupied_cells_layout():
    labels = _labels(np.random.default_rng(2))
    occupied, order, starts, counts = D.occupied_cells(labels)
    np.testing.assert_array_equal(occupied, np.unique(labels, axis=0))
    assert counts.sum() == len(labels) and np.all(counts > 0)
    np.testing.assert_array_equal(starts, np.r_[0, np.cumsum(counts)[:-1]])
    for j, row in enumerate(occupied):
        rows = order[starts[j]:starts[j] + counts[j]]
        np.testing.assert_array_equal(rows, np.flatnonzero(np.all(labels == row, axis=1)))    # ascending rows


def test_nearest_cell_against_brute_force_with_ties():
    rng = np.random.default_rng(3)
    labels = _labels(rng)
    keep = ~((labels[:, 0] == 1) & (labels[:, 1] == 1) & (labels[:, 2] == 1))          # an empty cell in group 1
    occupied, *_ = D.occupied_cells(labels[keep])
    grid = np.stack(np.meshgrid(np.arange(4), np.arange(4), indexing="ij"), -1).reshape(-1, 2)
    for g in (0, 1):
        cell, moved = D.nearest_cell(occupied, (g,), grid)
        for q, c, mv in zip(grid, cell, moved):
            best = min((int(np.sum((q - o[1:]) ** 2)), j) for j, o in enumerate(occupied) if o[0] == g)
            assert c == best[1] and mv == (best[0] != 0)                # ties go to the first occupied cell
    cell, moved = D.nearest_cell(occupied, (2,), grid)
    assert np.all(cell == -1) and np.all(moved)


def test_nearest_cell_multi_column_group():
    occupied = np.array([[0, 1, 0, 0], [0, 1, 2, 0], [1, 0, 1, 1]])
    cell, moved = D.nearest_cell(occupied, (0, 1), np.array([[1, 0], [2, 0], [0, 0], [3, 3]]))
    np.testing.assert_array_equal(cell, [0, 1, 0, 1])                  # [1, 0] ties between cells 0 and 1: first
    np.testing.assert_array_equal(moved, [True, False, False, True])
    cell, moved = D.nearest_cell(occupied, (1, 1), np.zeros((2, 2), np.int64))
    assert np.all(cell == -1) and np.all(moved)


# ---- draws ------------------------------------------------------------------------------------------------------

def test_cell_draw_and_jax_twin(x64):
    import jax.numpy as jnp
    rng = np.random.default_rng(4)
    occupied, order, starts, counts = D.occupied_cells(_labels(rng))
    cell = rng.integers(0, len(occupied), 1000)
    u = np.concatenate([rng.random(997), [0.0, np.nextafter(1.0, 0.0), 0.5]])
    got = D.cell_draw(order, starts[cell], counts[cell], u)
    np.testing.assert_array_equal(got, [order[starts[c] + int(np.floor(x * counts[c]))] for c, x in zip(cell, u)])
    dev = D.cell_draw_jax(jnp.asarray(order), jnp.asarray(starts[cell]), jnp.asarray(counts[cell]), jnp.asarray(u))
    np.testing.assert_array_equal(np.asarray(dev), got)


def _cells_by_key(key, order, starts, counts):
    """Per-cell rows sorted by key (stable), as a device library packs them."""
    return np.concatenate([order[s:s + c][np.argsort(key[order[s:s + c]], kind="stable")]
                           for s, c in zip(starts, counts)])


@pytest.mark.parametrize("dtype", DTYPES)
def test_key_pool_against_brute_force(dtype):
    rng = np.random.default_rng(5)
    key = rng.integers(0, 12, 60).astype(dtype)                        # many duplicate keys: tie handling
    rows = np.sort(rng.choice(60, 30, replace=False))
    query = np.concatenate([rng.integers(-2, 14, 200), [0, 11, 5]]).astype(dtype)
    for k in (1, 3, 8, 30):
        np.testing.assert_array_equal(D.key_pool(rows, key, query, k), _key_pool_loop(rows, key, query, k))


@pytest.mark.parametrize("unroll", (False, True))
@pytest.mark.parametrize("dtype", DTYPES)
def test_key_pool_jax_matches_numpy(x64, dtype, unroll):
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(6)
    labels = rng.integers(0, 5, (300, 1))
    key = rng.integers(0, 40, 300).astype(dtype)
    _, order, starts, counts = D.occupied_cells(labels)
    key_order = _cells_by_key(key, order, starts, counts)
    cell = rng.integers(0, len(counts), 400)
    query = rng.integers(-5, 45, 400).astype(dtype)
    k = 4
    iters = int(counts.max()).bit_length() + 1

    def run(sk, ko, kk, s, c, q):
        return D.key_pool_jax(sk, ko, kk, s, c, q, k, iters, unroll=unroll)
    args = [jnp.asarray(a) for a in (key[key_order], key_order, key, starts[cell], counts[cell], query)]
    eager = np.asarray(run(*args))
    np.testing.assert_array_equal(np.asarray(jax.jit(run)(*args)), eager)
    for j in range(len(counts)):
        sel = np.flatnonzero(cell == j)
        expect = D.key_pool(order[starts[j]:starts[j] + counts[j]], key, query[sel], k)
        np.testing.assert_array_equal(eager[sel], expect)


@pytest.mark.parametrize("unroll", (False, True))
@pytest.mark.parametrize("side", ("left", "right"))
def test_segment_searchsorted_jax(x64, side, unroll):
    import jax.numpy as jnp
    rng = np.random.default_rng(7)
    lengths = np.array([0, 1, 5, 17, 0, 9, 33])
    values = np.concatenate([np.sort(rng.integers(0, 10, n)).astype(float) for n in lengths])
    lo = np.r_[0, np.cumsum(lengths)[:-1]]
    seg = rng.integers(0, len(lengths), 500)
    x = rng.integers(-1, 12, 500).astype(float)
    iters = int(lengths.max()).bit_length() + 1
    got = D.segment_searchsorted_jax(jnp.asarray(values), jnp.asarray(lo[seg]), jnp.asarray(lo[seg] + lengths[seg]),
                                     jnp.asarray(x), side, iters, unroll=unroll)
    expect = [lo[s] + np.searchsorted(values[lo[s]:lo[s] + lengths[s]], v, side=side) for s, v in zip(seg, x)]
    np.testing.assert_array_equal(np.asarray(got), expect)


# ---- nearest donors ---------------------------------------------------------------------------------------------

def _points(rng, n, dtype=np.float64):
    return rng.integers(0, 20, (n, 2)).astype(dtype)                    # integer coordinates: exact ties


def _d2(a, b):
    return (a[:, None, 0] - b[None, :, 0]) ** 2 + (a[:, None, 1] - b[None, :, 1]) ** 2


@pytest.mark.parametrize("k", (1, 3, 50))
def test_nearest_rows_against_brute_force(k):
    rng = np.random.default_rng(8)
    lib, q = _points(rng, 40), _points(rng, 300)
    rows = np.sort(rng.choice(40, 25, replace=False))
    u = rng.random(len(q))
    donors, distance = D.nearest_rows(lambda sl: _d2(q[sl], lib[rows]), len(q), rows, k, u, chunk=7 * 25)
    full = _d2(q, lib[rows])
    for i in range(len(q)):
        r, d2 = _nearest_loop(full[i], rows, k, u[i])
        assert donors[i] == r and distance[i] == np.sqrt(d2)


def test_nearest_rows_without_candidates():
    donors, distance = D.nearest_rows(lambda sl: None, 3, np.zeros(0, np.int64), 2, np.zeros(3))
    np.testing.assert_array_equal(donors, -1)
    assert np.all(np.isnan(distance))


def _groups(rng, n_lib=200, n_query=500):
    lib_group = np.column_stack((rng.integers(0, 3, n_lib), rng.integers(0, 2, n_lib)))
    lib_group[lib_group[:, 0] == 2, 0] = 0                              # group (2, *) stays empty
    q_group = np.column_stack((rng.integers(0, 3, n_query), rng.integers(0, 2, n_query)))
    return lib_group, q_group


@pytest.mark.parametrize("k", (1, 4))
def test_nearest_by_group_against_brute_force(k):
    rng = np.random.default_rng(9)
    lib_group, q_group = _groups(rng)
    lib, q = _points(rng, len(lib_group)), _points(rng, len(q_group))
    u = rng.random(len(q))
    max_distance = 3.0
    donors, far = D.nearest_by_group(q_group, lib_group, lambda w, r: _d2(q[w], lib[r]), k, u, max_distance)
    for i in range(len(q)):
        rows = np.flatnonzero(np.all(lib_group == q_group[i], axis=1))
        if not len(rows):
            assert donors[i] == -1 and far[i]
            continue
        r, d2 = _nearest_loop(_d2(q[i:i + 1], lib[rows])[0], rows, k, u[i])
        assert donors[i] == r and far[i] == (d2 > max_distance ** 2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k,argmin", ((1, True), (1, False), (3, False)))
def test_nearest_in_window_jax_matches_host_rule(x64, k, argmin, dtype):
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(10)
    lib_group, q_group = _groups(rng)
    lib, q = _points(rng, len(lib_group), dtype), _points(rng, len(q_group), dtype)
    u = rng.random(len(q))
    max_distance = 4.0
    codes, group = np.unique(lib_group, axis=0, return_inverse=True)
    order, start, count, ks, window = D.window_table(group.reshape(-1), lib[:, 0], len(codes), max_distance)
    slot = np.array([next((j for j, c in enumerate(codes) if np.array_equal(c, g)), -1) for g in q_group])
    st = np.where(slot >= 0, start[np.maximum(slot, 0)], 0)
    ct = np.where(slot >= 0, count[np.maximum(slot, 0)], 0)
    iters = int(count.max()).bit_length() + 1
    other = jnp.asarray(lib[order, 1])

    def run(ks_, order_, st_, ct_, qx, qy, u_):
        def metric(ci):                                                 # >= the key difference: the window is exact
            return (qx[:, None] - ks_[ci]) ** 2 + (qy[:, None] - other[ci]) ** 2
        return D.nearest_in_window_jax(ks_, order_, st_, ct_, qx, max_distance, window, iters, metric, u_, k=k,
                                       argmin=argmin)
    args = [jnp.asarray(a) for a in (ks, order, st, ct, q[:, 0], q[:, 1], u)]
    row, far = (np.asarray(a) for a in run(*args))
    row_jit, far_jit = (np.asarray(a) for a in jax.jit(run)(*args))
    np.testing.assert_array_equal(row_jit, row)
    np.testing.assert_array_equal(far_jit, far)
    host, host_far = D.nearest_by_group(q_group, lib_group, lambda w, r: _d2(q[w], lib[r]), k, u, max_distance)
    np.testing.assert_array_equal(far, host_far)
    np.testing.assert_array_equal(row[~far], host[~far])
    assert np.all(far[slot < 0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_nearest_in_window_tiers_are_bit_for_bit(x64, dtype):
    """window_tiers (k=1, argmin): the call runs at the smallest width holding its widest key window; rows and far
    equal the full window's bit for bit, for calls whose widest window picks each tier (one query, a few, all)."""
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(12)
    lib_group, q_group = _groups(rng)
    lib, q = _points(rng, len(lib_group), dtype), _points(rng, len(q_group), dtype)
    u = rng.random(len(q))
    max_distance = 4.0
    codes, group = np.unique(lib_group, axis=0, return_inverse=True)
    order, start, count, ks, window = D.window_table(group.reshape(-1), lib[:, 0], len(codes), max_distance)
    assert window >= 8
    slot = np.array([next((j for j, c in enumerate(codes) if np.array_equal(c, g)), -1) for g in q_group])
    st = np.where(slot >= 0, start[np.maximum(slot, 0)], 0)
    ct = np.where(slot >= 0, count[np.maximum(slot, 0)], 0)
    iters = int(count.max()).bit_length() + 1
    other = jnp.asarray(lib[order, 1])
    tiers = (1, 2, window // 4, window // 2)

    def run(tiers_, ks_, order_, st_, ct_, qx, qy, u_):
        def metric(ci):
            return (qx[:, None] - ks_[ci]) ** 2 + (qy[:, None] - other[ci]) ** 2
        return D.nearest_in_window_jax(ks_, order_, st_, ct_, qx, max_distance, window, iters, metric, u_,
                                       window_tiers=tiers_)
    full_run, tier_run = jax.jit(partial(run, None)), jax.jit(partial(run, tiers))
    n = len(q)
    for pick in (np.arange(n), np.arange(min(n, 5)), np.array([int(np.argmin(np.where(ct > 0, ct, 1 << 30)))]),
                 np.flatnonzero(ct == 0)[:3]):
        if not len(pick):
            continue
        args = [jnp.asarray(a[pick]) for a in (st, ct, q[:, 0], q[:, 1], u)]
        a = full_run(jnp.asarray(ks), jnp.asarray(order), *args)
        b = tier_run(jnp.asarray(ks), jnp.asarray(order), *args)
        for x, y in zip(a, b):
            assert np.asarray(x).tobytes() == np.asarray(y).tobytes(), len(pick)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", (1, 3))
def test_nearest_centered_device_matches_host_and_window(x64, k, dtype):
    """nearest_centered_jax: same donors as the host rule (also under jit); exact k nearest when the group fits in
    the window; the same pick as nearest_in_window_jax wherever that one is not far; a donor for every non-empty
    group, an empty group gives distance inf."""
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(11)
    lib_group, q_group = _groups(rng)
    lib, q = _points(rng, len(lib_group), dtype), _points(rng, len(q_group), dtype)
    u = rng.random(len(q))
    max_distance = 4.0
    codes, group = np.unique(lib_group, axis=0, return_inverse=True)
    order, start, count, ks, window = D.window_table(group.reshape(-1), lib[:, 0], len(codes), max_distance)
    window = max(window, k)
    slot = np.array([next((j for j, c in enumerate(codes) if np.array_equal(c, g)), -1) for g in q_group])
    st = np.where(slot >= 0, start[np.maximum(slot, 0)], 0)
    ct = np.where(slot >= 0, count[np.maximum(slot, 0)], 0)
    iters = int(count.max()).bit_length() + 1
    other = lib[order, 1]

    def run(ks_, order_, st_, ct_, qx, qy, u_, w):
        oth = jnp.asarray(other)

        def metric(ci):
            return (qx[:, None] - ks_[ci]) ** 2 + (qy[:, None] - oth[ci]) ** 2
        return D.nearest_centered_jax(ks_, order_, st_, ct_, qx, max_distance, w, iters, metric, u_, k=k)
    args = [jnp.asarray(a) for a in (ks, order, st, ct, q[:, 0], q[:, 1], u)]
    row, d2 = (np.asarray(a) for a in run(*args, window))
    row_jit, d2_jit = (np.asarray(a) for a in jax.jit(run, static_argnums=7)(*args, window))
    np.testing.assert_array_equal(row_jit, row)
    np.testing.assert_array_equal(d2_jit, d2)

    def host_metric(i, pos):
        return (float(q[i, 0]) - ks[pos].astype(float)) ** 2 + (float(q[i, 1]) - other[pos].astype(float)) ** 2
    hrow, hd2 = D.nearest_centered(ks.astype(float), order, st, ct, q[:, 0].astype(float), max_distance, window,
                                    host_metric, u, k=k)
    ok = ct > 0
    np.testing.assert_array_equal(row[ok], hrow[ok])
    assert np.all(np.isinf(d2[~ok])) and np.all(hrow[~ok] == -1) and np.all(np.isfinite(d2[ok]))
    # a window as large as the largest group: the exact k nearest of the whole group
    big = int(count.max())
    brow, _ = (np.asarray(a) for a in run(*args, big))
    for i in np.flatnonzero(ok):
        rows = np.flatnonzero(np.all(lib_group == q_group[i], axis=1))
        r, _ = _nearest_loop(_d2(q[i:i + 1], lib[rows])[0], rows, k, u[i])
        assert brow[i] == r
    # where the max-distance window finds a donor, the centred window picks the same one
    wrow, far = (np.asarray(a) for a in D.nearest_in_window_jax(
        *args[:4], args[4], max_distance, window, iters,
        lambda ci: (args[4][:, None] - args[0][ci]) ** 2 + (args[5][:, None] - jnp.asarray(other)[ci]) ** 2,
        args[6], k=k, argmin=False))
    np.testing.assert_array_equal(row[~far], wrow[~far])
    # queries beyond every key of their group: the window sits at the group's edge (its first or last rows), and the
    # pick is the k nearest of those rows, however far
    qe = np.column_stack((np.where(np.arange(len(q)) % 2 == 0, -15.0, 35.0), q[:, 1])).astype(dtype)
    erow, ed2 = (np.asarray(a) for a in run(args[0], args[1], args[2], args[3], jnp.asarray(qe[:, 0]),
                                             jnp.asarray(qe[:, 1]), args[6], window))
    for i in np.flatnonzero(ct > 0):
        n = min(window, int(ct[i]))
        pos = np.arange(st[i], st[i] + n) if qe[i, 0] < 0 else np.arange(st[i] + ct[i] - n, st[i] + ct[i])
        rows = order[pos]
        d2 = (float(qe[i, 0]) - ks[pos].astype(float)) ** 2 + (float(qe[i, 1]) - other[pos].astype(float)) ** 2
        r, dd = _nearest_loop(d2, rows, k, u[i])
        assert erow[i] == r and ed2[i] == dd and dd > max_distance ** 2


def test_window_table_layout():
    group = np.array([2, 0, 2, 2, 0, 2])
    key = np.array([5.0, 1.0, 1.0, 5.0, 9.0, 2.0])
    order, start, count, ks, window = D.window_table(group, key, 4, 1.0)
    np.testing.assert_array_equal(order, [1, 4, 2, 5, 0, 3])                 # (group, key, row)
    np.testing.assert_array_equal(start, [0, 2, 2, 6])
    np.testing.assert_array_equal(count, [2, 0, 4, 0])
    np.testing.assert_array_equal(ks, key[order])
    assert window == 2                                                     # keys (1, 2) and (5, 5) within 2


# ---- pattern gathers --------------------------------------------------------------------------------------------

def _offsets(rng, n):
    return np.r_[0, np.cumsum(rng.integers(0, 5, n))].astype(np.int64)


def test_gather_rows_against_loop():
    rng = np.random.default_rng(11)
    offsets = _offsets(rng, 30)
    donors = rng.integers(-1, 30, 50)
    supported, out, row, source = D.gather_rows(offsets, donors)
    np.testing.assert_array_equal(supported, donors >= 0)
    expect_row, expect_source = [], []
    for i, d in enumerate(donors):
        if d >= 0:
            expect_row += [i] * int(offsets[d + 1] - offsets[d])
            expect_source += list(range(offsets[d], offsets[d + 1]))
    np.testing.assert_array_equal(row, expect_row)
    np.testing.assert_array_equal(source, expect_source)
    np.testing.assert_array_equal(np.diff(out), np.bincount(row, minlength=len(donors)))
    supported, out, row, source = D.gather_rows(offsets, np.full(4, -1))
    assert not supported.any() and len(row) == len(source) == 0 and np.all(out == 0)


@pytest.mark.parametrize("spare", (5, 0, -7))
def test_gather_rows_jax_matches_numpy_and_counts_overflow(x64, spare):
    import jax.numpy as jnp
    rng = np.random.default_rng(12)
    offsets = _offsets(rng, 30)
    donors = rng.integers(-1, 30, 50)
    _, out, row, source = D.gather_rows(offsets, donors)
    capacity = int(out[-1]) + spare
    r, s, valid, d, overflow = (np.asarray(a) for a in D.gather_rows_jax(jnp.asarray(offsets), jnp.asarray(donors),
                                                                          capacity))
    m = min(capacity, int(out[-1]))
    assert valid.sum() == m and np.all(valid[:m]) and int(overflow) == max(-spare, 0)
    np.testing.assert_array_equal(r[:m], row[:m])
    np.testing.assert_array_equal(s[:m], source[:m])
    assert np.all(s[m:] == 0)
    np.testing.assert_array_equal(d, np.maximum(donors, 0))


# ---- frames -----------------------------------------------------------------------------------------------------

def test_frame_is_right_handed_with_z_along_the_direction():
    rng = np.random.default_rng(13)
    u = np.concatenate([rng.normal(size=(200, 3)), [[0, 0, 1.0], [0, 0, -2.0], [1.0, 0, 0]]])
    f = D.frame(u)
    np.testing.assert_allclose(np.einsum("nji,njk->nik", f, f), np.broadcast_to(np.eye(3), f.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(f), 1.0, atol=1e-12)
    np.testing.assert_allclose(f[:, :, 2], u / np.linalg.norm(u, axis=1)[:, None], atol=1e-12)
    steep = np.abs(f[:, 2, 2]) > .9
    assert np.all(f[steep, 0, 0] == 0)                                 # x = (1, 0, 0) x z has no x component
    assert np.all(f[~steep, 2, 0] == 0)                                # x = (0, 0, 1) x z has no z component
    for bad in (np.zeros((1, 3)), np.ones((2, 2)), np.array([[np.nan, 0, 1.0]])):
        with pytest.raises(ValueError):
            D.frame(bad)


# ---- symmetric transfers ----------------------------------------------------------------------------------------

def _rotate_loop(v, a):
    out = []
    for (x, y, z), t in zip(v, np.broadcast_to(a, (len(v),))):
        m = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
        out.append(m @ np.array([x, y, z]))
    return np.array(out).reshape(len(v), 3)


def test_rotate_z_against_matrix_and_invariants():
    rng = np.random.default_rng(21)
    v = rng.normal(size=(300, 3)) * 100
    a = rng.uniform(-2 * np.pi, 2 * np.pi, 300)
    r = D.rotate_z(v, a)
    np.testing.assert_allclose(r, _rotate_loop(v, a), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(r[:, 2], v[:, 2])                                  # the axis component is kept
    np.testing.assert_allclose(np.hypot(r[:, 0], r[:, 1]), np.hypot(v[:, 0], v[:, 1]), rtol=1e-13)
    np.testing.assert_allclose(D.rotate_z(r, -a), v, rtol=0, atol=1e-10)              # inverse
    np.testing.assert_allclose(D.rotate_z(v, 0.7), _rotate_loop(v, 0.7), rtol=0, atol=1e-10)   # scalar angle
    np.testing.assert_allclose(D.rotate_z([[1.0, 0, 0]], np.pi / 2), [[0, 1.0, 0]], atol=1e-15)  # counter-clockwise
    with pytest.raises(ValueError):
        D.rotate_z(np.ones((3, 2)), 0.0)


def test_symmetric_transfer_turns_donor_to_query_and_shifts():
    rng = np.random.default_rng(22)
    n = 200
    entry = rng.normal(size=(n, 3))                                   # donor entrance positions
    phi_d = np.arctan2(entry[:, 1], entry[:, 0])
    out_x, out_p = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))    # donor outcome, global-like frame
    t, dt = rng.uniform(0, 100, n), rng.uniform(-5, 5, n)
    phi_q = rng.uniform(-np.pi, np.pi, n)
    (x, p), (t2,) = D.symmetric_transfer((out_x, out_p), phi_d, phi_q, (t,), (dt,))
    np.testing.assert_allclose(x, D.rotate_z(out_x, phi_q - phi_d), rtol=0, atol=1e-12)
    np.testing.assert_allclose(p, D.rotate_z(out_p, phi_q - phi_d), rtol=0, atol=1e-12)
    np.testing.assert_allclose(t2, t + dt)
    # stored in the entrance-azimuth frame, drawn with donor angle 0: the same placement
    (xs, ps), _ = D.symmetric_transfer((D.rotate_z(out_x, -phi_d), D.rotate_z(out_p, -phi_d)), 0.0, phi_q)
    np.testing.assert_allclose(xs, x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ps, p, rtol=0, atol=1e-12)
    # the donor's own azimuth gives the donor back
    (x0,), _ = D.symmetric_transfer((out_x,), phi_d, phi_d)
    np.testing.assert_allclose(x0, out_x, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="shifts"):
        D.symmetric_transfer((out_x,), 0.0, 0.0, (t,), ())


@pytest.mark.parametrize("dtype", DTYPES)
def test_symmetric_transfer_jax_matches_numpy(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", dtype == np.float64)
    try:
        rng = np.random.default_rng(23)
        n = 500
        v = (rng.normal(size=(n, 3)) * 500).astype(dtype)
        w = rng.normal(size=(n, 3)).astype(dtype)
        t, dt = rng.uniform(0, 1000, n).astype(dtype), rng.uniform(-5, 5, n).astype(dtype)
        a0, a1 = rng.uniform(-np.pi, np.pi, n).astype(dtype), rng.uniform(-np.pi, np.pi, n).astype(dtype)
        (vn, wn), (tn,) = D.symmetric_transfer((v, w), a0, a1, (t,), (dt,))
        (vj, wj), (tj,) = jax.jit(lambda *x: D.symmetric_transfer_jax(x[:2], x[2], x[3], (x[4],), (x[5],)))(
            *(jnp.asarray(z) for z in (v, w, a0, a1, t, dt)))
        assert vj.dtype == dtype and wj.dtype == dtype and tj.dtype == dtype
        tol = dict(rtol=0, atol=2e-3 if dtype == np.float32 else 1e-9)                  # |v| up to ~2000 mm
        np.testing.assert_allclose(np.asarray(vj), vn, **tol)
        np.testing.assert_allclose(np.asarray(wj), wn, rtol=0, atol=5e-6 if dtype == np.float32 else 1e-12)
        np.testing.assert_allclose(np.asarray(tj), tn, rtol=1e-6 if dtype == np.float32 else 1e-14)
        rj = D.rotate_z_jax(jnp.asarray(v), jnp.asarray(a1))
        np.testing.assert_allclose(np.asarray(rj), D.rotate_z(v, a1), **tol)
        np.testing.assert_array_equal(np.asarray(vj)[:, 2], v[:, 2])
        rs = D.rotate_z_jax(jnp.asarray(v), dtype(0.7))                                  # one angle for every row
        np.testing.assert_allclose(np.asarray(rs), D.rotate_z(v, 0.7), **tol)
        with pytest.raises(TypeError, match="floating"):
            D.rotate_z_jax(jnp.asarray(v.astype(np.int32)), 0.7)
        with pytest.raises(TypeError, match="floating"):
            D.symmetric_transfer_jax((jnp.asarray(v),), 0.0, 0.7, (jnp.arange(n),), (jnp.asarray(dt),))
        with pytest.raises(ValueError, match="shape"):
            D.rotate_z_jax(jnp.asarray(v[0]), 0.7)
        with pytest.raises(ValueError, match="shifts"):
            D.symmetric_transfer_jax((jnp.asarray(v),), 0.0, 0.7, (jnp.asarray(t),), ())
    finally:
        jax.config.update("jax_enable_x64", previous)
