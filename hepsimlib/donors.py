"""Donor libraries: whole recorded patterns (a shower, a trial) drawn per query from binned cells (docs/donors.md).

A donor library holds one row per recorded entry (its group labels, its cell indices and its keys) and the entry's
pattern rows in CSR layout (``offsets``). A query finds its cell, falls back to the nearest occupied cell of its
group when its own is empty, draws a donor row and gathers that donor's pattern rows. Ported from the Mu2e fast
simulation's calorimeter shower libraries (whole-shower binned draws and nearest-donor selection).

Host side (NumPy): ``cell_index`` (closed upper edge), ``occupied_cells``, ``nearest_cell``, ``cell_draw``,
``key_pool``, ``nearest_rows``, ``nearest_by_group``, ``window_table``, ``nearest_centered``, ``gather_rows``,
``frame``, ``rotate_z`` and ``symmetric_transfer``. Device side (JAX, imported inside each function):
``cell_index_jax``, ``cell_draw_jax``, ``segment_searchsorted_jax``, ``key_pool_jax``, ``ranked_pick_jax``,
``nearest_in_window_jax``, ``nearest_in_window_tiered_jax``, ``nearest_centered_jax`` and ``gather_rows_jax``
(with the same float64 uniforms they draw the same donors as the host), ``rotate_z_jax`` and
``symmetric_transfer_jax`` (in the vectors' floating dtype). Draw indices are int64 (JAX needs x64);
``jnp.searchsorted`` keeps its own index dtype. What the groups, cells, keys and distances mean, and how a donor's
pattern is placed at the query, stay with the caller (``symmetric_transfer`` places it by a rotation the caller
declares).
"""
from __future__ import annotations

import numpy as np

# ---- cells (NumPy) ----------------------------------------------------------------------------------------------


def cell_index(edges, values):
    """(bin index clipped to [0, nbins - 1], outside flag) per value. Closed upper edge: ``values == edges[-1]`` is
    inside, in the last bin; outside is ``v < edges[0]`` or ``v > edges[-1]`` (``hepsimlib.library.axes.domain_codes``
    counts ``v >= edges[-1]`` as ABOVE)."""
    index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
    return index, (values < edges[0]) | (values > edges[-1])


def occupied_cells(labels):
    """Occupied cells of a library from per-row labels (N, L) (group columns, then cell columns): ``(occupied,
    order, starts, counts)``, the unique label rows in ``np.unique`` order and the library rows of occupied cell j,
    ``order[starts[j]:starts[j] + counts[j]]``, in ascending row order."""
    occupied, inverse = np.unique(labels, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(occupied))
    starts = np.r_[0, np.cumsum(counts[:-1])]
    return occupied, order, starts, counts


def nearest_cell(occupied, group, cells):
    """Nearest occupied cell of ``group`` (the leading label columns) for each query cell (M, C) of that group, by
    squared bin-index distance, ties to the first occupied cell in ``np.unique`` order. Returns (cell, moved): the
    index into ``occupied`` and whether it is not the query's own cell; a group with no occupied cell gives -1 and
    True for every query."""
    group = np.atleast_1d(np.asarray(group))
    width = len(group)
    pool = np.flatnonzero(np.all(occupied[:, :width] == group, axis=1))
    if not len(pool):
        return np.full(len(cells), -1, np.int64), np.ones(len(cells), bool)
    distance = np.sum((cells[:, None, :] - occupied[pool, width:][None, :, :]) ** 2, axis=2)
    near = np.argmin(distance, axis=1)
    return pool[near], distance[np.arange(len(cells)), near] != 0


def cell_draw(order, start, count, uniform):
    """Uniform row of a cell: ``order[start + floor(uniform * count)]`` (start, count gathered per query; uniform in
    [0, 1)). No clamp: an empty cell (count 0) gives ``order[start]``, mask it. Host and device agree for float64
    uniforms (NumPy computes float32 * int64 in float64, JAX in float32)."""
    return order[start + (uniform * count).astype(np.int64)]


def key_pool(rows, key, query, k):
    """The ``k`` rows nearest each query in a scalar key, ties by row, as (M, k) sorted by row.

    ``rows`` (ascending library rows of one cell, at least ``k``), ``key`` per library row, ``query`` (M,). The
    key-sorted rows on either side of the query bracket the nearest k; left-hand duplicate keys are canonicalized to
    the first rows of each tie, also when the candidate window begins partway through that tie.
    """
    sorted_rows = rows[np.argsort(key[rows], kind="stable")]
    sorted_key = key[sorted_rows]
    split = np.searchsorted(sorted_key, query, side="left")
    left = split[:, None] - k + np.arange(k)
    right = split[:, None] + np.arange(k)
    valid_left = left >= 0
    valid_right = right < len(rows)
    left = np.maximum(left, 0)
    first = np.searchsorted(sorted_key, sorted_key[left], side="left")
    left = first + left - np.maximum(first, np.maximum(split - k, 0)[:, None])
    candidates = sorted_rows[np.column_stack((left, np.minimum(right, len(rows) - 1)))]
    distance = np.abs(key[candidates] - query[:, None])
    distance[~np.column_stack((valid_left, valid_right))] = np.inf
    nearest = np.lexsort((candidates, distance), axis=1)[:, :k]
    return np.sort(np.take_along_axis(candidates, nearest, axis=1), axis=1)


# ---- nearest donors (NumPy) -------------------------------------------------------------------------------------

def nearest_rows(metric, n, rows, k, uniform, *, chunk=4_000_000):
    """One donor per query among the ``k`` candidate ``rows`` nearest it.

    ``metric(sl)`` returns the squared distances (len(sl), len(rows)) of the queries in slice ``sl`` to every
    candidate; the queries run in chunks of about ``chunk`` distances. Candidates are ordered by distance, ties by
    row, and ``uniform`` picks ``min(floor(u m), m - 1)`` of the m = min(k, len(rows)). Returns (donor rows, distance
    = sqrt of the metric); -1 and NaN without candidates.
    """
    rows = np.asarray(rows, np.int64)
    k = min(int(k), len(rows))
    donors = np.full(n, -1, np.int64)
    distance = np.full(n, np.nan)
    if not n or not k:
        return donors, distance
    step = max(1, chunk // len(rows))
    for lo in range(0, n, step):
        sl = slice(lo, min(n, lo + step))
        d2 = metric(sl)
        if k < len(rows):
            # the k smallest by (distance, row): all below the k-th distance, then the lowest rows at it
            kth = np.partition(d2, k - 1, axis=1)[:, k - 1:k]
            below = d2 < kth
            at = d2 == kth
            chosen = below | (at & (np.cumsum(at, axis=1) <= k - below.sum(axis=1, keepdims=True)))
            near = np.nonzero(chosen)[1].reshape(-1, k)
        else:
            near = np.tile(np.arange(len(rows)), (d2.shape[0], 1))
        nd2 = np.take_along_axis(d2, near, axis=1)
        order = np.lexsort((rows[near], nd2), axis=1)
        near, nd2 = np.take_along_axis(near, order, axis=1), np.take_along_axis(nd2, order, axis=1)
        pick = np.minimum((np.asarray(uniform[sl]) * k).astype(np.int64), k - 1)
        donors[sl] = rows[near[np.arange(len(pick)), pick]]
        distance[sl] = np.sqrt(nd2[np.arange(len(pick)), pick])
    return donors, distance


def nearest_by_group(query_group, library_group, metric, k, uniform, max_distance):
    """(donor row, far) per query: among the library rows whose group label row equals the query's, the ``k``
    nearest by ``metric(where, rows)`` (squared distances, queries ``where`` x candidate ``rows``), ties by row, one
    picked by ``min(floor(u m), m - 1)``. ``far``: the pick is farther than ``max_distance`` or the group is empty
    (donor -1)."""
    n = len(query_group)
    donors = np.full(n, -1, np.int64)
    far = np.ones(n, bool)
    for g in np.unique(query_group, axis=0):
        where = np.flatnonzero(np.all(query_group == g, axis=1))
        rows = np.flatnonzero(np.all(library_group == g, axis=1))
        if not len(rows):
            continue
        d2 = metric(where, rows)
        m = min(k, len(rows))
        rank = np.lexsort((np.broadcast_to(rows, d2.shape), d2), axis=1)[:, :m]
        pick = np.minimum((uniform[where] * m).astype(np.int64), m - 1)
        chosen = rank[np.arange(len(where)), pick]
        donors[where] = rows[chosen]
        far[where] = d2[np.arange(len(where)), chosen] > max_distance * max_distance
    return donors, far


def window_table(group, key, n_groups, max_distance):
    """Host table of :func:`nearest_in_window_jax`: library rows sorted by (group, key, row) (``group`` an integer
    code in [0, n_groups) per row), per-group start and count (int64), the sorted keys and the window width, the
    most rows of one group within 2 ``max_distance`` in key (at least 1). Returns (order, start, count, sorted key,
    window)."""
    rows = np.arange(len(key))
    order = np.lexsort((rows, key, group))
    count = np.bincount(group, minlength=n_groups).astype(np.int64)
    start = np.r_[0, np.cumsum(count[:-1])].astype(np.int64)
    ks = key[order]
    window = 1
    for s0, c0 in zip(start[count > 0], count[count > 0]):
        kg = ks[s0:s0 + c0]
        window = max(window, int(np.max(np.searchsorted(kg, kg + 2 * max_distance, side="right") - np.arange(c0))))
    return order, start, count, ks, window


def _centered_span(sorted_key, start, count, query, max_distance, window):
    """First sorted position and size of the centred window of each query (host): see nearest_centered_jax."""
    lo_md, hi_md = (np.array([s + np.searchsorted(sorted_key[s:s + c], q + sgn * max_distance, side=side)
                              for s, c, q in zip(start, count, query)], np.int64).reshape(len(query))
                    for sgn, side in ((-1, "left"), (1, "right")))
    n = np.minimum(window, count)
    lo = np.clip(lo_md - (window - np.minimum(hi_md - lo_md, window)) // 2, start, start + count - n)
    return lo, n


def nearest_centered(sorted_key, sorted_rows, start, count, query, max_distance, window, metric, uniform, *, k=1):
    """Host rule of :func:`nearest_centered_jax`: (row, squared distance) per query, among ``min(window, count)``
    rows of its group around it in sorted key (the window centred on the rows within ``max_distance`` in key, or on
    the query's insertion point, and shifted to stay inside the group). ``metric(i, positions)`` returns the squared
    distances of query ``i`` to the rows at sorted ``positions``. The k nearest by (distance, row), one picked by
    ``min(floor(u m), m - 1)``, m = min(k, rows in the window). Row -1 and distance inf for an empty group. Unlike
    the max-distance window, every query of a non-empty group gets a donor, its nearest candidates however far: the
    caller judges the distance."""
    start, count = np.asarray(start, np.int64), np.asarray(count, np.int64)
    lo, n = _centered_span(sorted_key, start, count, np.asarray(query), max_distance, int(window))
    row = np.full(len(lo), -1, np.int64)
    d2c = np.full(len(lo), np.inf)
    for i in range(len(lo)):
        if n[i] == 0:
            continue
        pos = np.arange(lo[i], lo[i] + n[i])
        d2 = np.maximum(np.asarray(metric(i, pos), float), 0.0)
        rows = np.asarray(sorted_rows)[pos]
        rank = np.lexsort((rows, d2))
        m = min(k, int(n[i]))
        j = rank[min(int(uniform[i] * m), m - 1)]
        row[i], d2c[i] = rows[j], d2[j]
    return row, d2c


# ---- patterns (NumPy) -------------------------------------------------------------------------------------------

def gather_rows(offsets, donors):
    """Pattern rows of each query's donor (CSR ``offsets`` per library row; donor -1 has none). Returns (supported,
    query offsets, query row of each gathered row, source row in the library's pattern arrays)."""
    n = len(donors)
    supported = donors >= 0
    length = np.zeros(n, dtype=np.int64)
    length[supported] = np.diff(offsets)[donors[supported]]
    out = np.r_[0, np.cumsum(length)]
    row = np.repeat(np.arange(n), length)
    source = offsets[donors[row]] + np.arange(out[-1]) - np.repeat(out[:-1], length)
    return supported, out, row, source


def frame(direction):
    """Right-handed column frames (N, 3, 3) with z along each direction (N, 3); x from the global z axis, or the
    global x axis when |z_z| > 0.9."""
    u = np.asarray(direction, dtype=float)
    if u.ndim != 2 or u.shape[1] != 3 or not np.all(np.isfinite(u)):
        raise ValueError("direction must have finite shape (N,3)")
    norm = np.linalg.norm(u, axis=1)
    if np.any(norm == 0):
        raise ValueError("direction must be nonzero")
    z = u / norm[:, None]
    reference = np.zeros_like(z)
    reference[:, 2] = 1
    reference[np.abs(z[:, 2]) > .9] = (1, 0, 0)
    x = np.cross(reference, z)
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(z, x)
    return np.stack((x, y, z), axis=2)


# ---- symmetric transfers (NumPy) --------------------------------------------------------------------------------

def _vectors(v):
    v = np.asarray(v, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"vectors must have shape (N, 3), not {v.shape}")
    return v


def rotate_z(vectors, angle):
    """Rotate 3-vectors (N, 3) about the frame's z axis by ``angle`` [rad] per row (broadcast), counter-clockwise
    seen from +z. Positions about an axis through the origin and directions or momenta alike; float64."""
    v = _vectors(vectors)
    a = np.broadcast_to(np.asarray(angle, dtype=float), (v.shape[0],))
    c, s = np.cos(a), np.sin(a)
    return np.stack((c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]), axis=1)


def symmetric_transfer(vectors, donor_angle, query_angle, scalars=(), shifts=()):
    """Place a donor's recorded outcome at a query related to the donor's entrance by a rotation about z.

    ``vectors``: a sequence of (N, 3) arrays of the donor outcome (exit position, momentum, ...) in a frame whose z is
    the symmetry axis; each is rotated by ``query_angle - donor_angle`` about z, so a donor stored in its own
    entrance-azimuth frame (``donor_angle`` 0, see :func:`rotate_z` with minus the entrance azimuth) is turned to the
    query's. ``scalars`` and ``shifts``: sequences of equal length; each scalar array gets its shift added (a time
    offset, an energy difference between the query and the donor; the vectors are not rescaled, so keeping a momentum
    consistent with a shifted energy is the caller's). Returns (tuple of rotated vectors, tuple of
    shifted scalars). The symmetry is the caller's assumption: declare it in the library manifest ``assumptions``
    and test it (docs/donors.md)."""
    if len(scalars) != len(shifts):
        raise ValueError(f"{len(scalars)} scalars but {len(shifts)} shifts")
    turn = np.asarray(query_angle, dtype=float) - np.asarray(donor_angle, dtype=float)
    return (tuple(rotate_z(v, turn) for v in vectors),
            tuple(np.asarray(x, dtype=float) + np.asarray(d, dtype=float) for x, d in zip(scalars, shifts)))


# ---- JAX twins --------------------------------------------------------------------------------------------------

def cell_index_jax(edges, values):
    """:func:`cell_index` on device arrays (``jnp.searchsorted``'s default method)."""
    import jax.numpy as jnp
    index = jnp.clip(jnp.searchsorted(edges, values, side="right") - 1, 0, edges.shape[0] - 2)
    return index, (values < edges[0]) | (values > edges[-1])


def cell_draw_jax(order, start, count, uniform):
    """:func:`cell_draw` on device arrays (int64 index)."""
    import jax.numpy as jnp
    return order[start + (uniform * count).astype(jnp.int64)]


def segment_searchsorted_jax(values, lo, hi, x, side, iters, *, unroll=False):
    """Searchsorted of ``x`` in ``values[lo:hi]`` per element (sorted segments of one array), as an absolute index,
    by ``iters`` bisection steps (enough: ``max(hi - lo).bit_length() + 1``). ``side`` "left" or "right".
    ``unroll=False`` runs the steps in a ``jax.lax.fori_loop`` (fast to compile next to large fused code);
    ``unroll=True`` traces them one by one. Both give the same result."""
    import jax.numpy as jnp

    def step(lo, hi):
        mid = (lo + hi) // 2
        v = values[jnp.clip(mid, 0, values.shape[0] - 1)]
        go = (v < x) if side == "left" else (v <= x)
        active = lo < hi
        return jnp.where(active & go, mid + 1, lo), jnp.where(active & ~go, mid, hi)
    if unroll:
        for _ in range(iters):
            lo, hi = step(lo, hi)
        return lo
    import jax
    lo, hi = jax.lax.fori_loop(0, iters, lambda _, c: step(*c), (lo, jnp.broadcast_to(hi, lo.shape)))
    return lo


def key_pool_jax(sorted_key, key_order, key, start, count, query, k, iters, *, unroll=False):
    """:func:`key_pool` on device arrays for every query at once: cell j's rows sorted by key (stable) are
    ``key_order[start:start + count]`` with keys ``sorted_key``; ``key`` per library row. Returns (M, k) rows sorted by
    row; a cell with fewer than k rows gives repeated or padded entries, so use it only where count > k.
    ``iters`` and ``unroll`` as :func:`segment_searchsorted_jax`."""
    import jax.numpy as jnp
    split = segment_searchsorted_jax(sorted_key, start, start + count, query, "left", iters, unroll=unroll) - start
    ar = jnp.arange(k)
    left = split[:, None] - k + ar
    right = split[:, None] + ar
    valid_left = left >= 0
    valid_right = right < count[:, None]
    left = jnp.maximum(left, 0)
    lv = sorted_key[jnp.clip(start[:, None] + left, 0, sorted_key.shape[0] - 1)]
    first = segment_searchsorted_jax(sorted_key, jnp.broadcast_to(start[:, None], left.shape),
                                     jnp.broadcast_to((start + count)[:, None], left.shape), lv, "left", iters,
                                     unroll=unroll) - start[:, None]
    left = first + left - jnp.maximum(first, jnp.maximum(split - k, 0)[:, None])
    pos = jnp.concatenate([left, jnp.minimum(right, count[:, None] - 1)], axis=1)
    cand = key_order[jnp.clip(start[:, None] + pos, 0, key_order.shape[0] - 1)]
    dist = jnp.abs(key[cand] - query[:, None])
    dist = jnp.where(jnp.concatenate([valid_left, valid_right], axis=1), dist, jnp.inf)
    rank = jnp.lexsort((cand, dist), axis=1)[:, :k]
    return jnp.sort(jnp.take_along_axis(cand, rank, axis=1), axis=1)


SELECT_MAX_K = 32   # ranked picks with k up to this select the k nearest pass by pass; larger k sort the window


def ranked_pick_jax(d2, rows, pick, k):
    """Window position (M,) of each query's ``pick``-th entry in the order of (distance, row, position): the position
    ``jnp.lexsort((rows, d2), axis=1)[:, pick]`` gives, with JAX's float order (-0.0 equal to 0.0, every NaN after
    inf), for floating d2 (M, window >= 1) and integer rows (M, window). Precondition (not checked):
    ``0 <= pick < min(k, window)``; the selection returns position 0 for a pick beyond its passes. For ``k`` up to
    :data:`SELECT_MAX_K` it takes ``min(k, window)`` passes, each removing the first entry of the smallest (distance,
    row), instead of sorting the window: the same position, at a cost of about k x window. ``k`` is static."""
    import jax
    import jax.numpy as jnp
    w = d2.shape[1]
    if k > SELECT_MAX_K:
        rank = jnp.lexsort((rows, d2), axis=1)
        return jnp.take_along_axis(rank, pick[:, None], axis=1)[:, 0]
    nan = jnp.isnan(d2)
    big = jnp.iinfo(rows.dtype).max
    pos = jnp.arange(w)

    def step(i, c):
        alive, chosen = c
        num = alive & ~nan
        m = jnp.min(jnp.where(num, d2, jnp.inf), axis=1)
        cand = jnp.where(jnp.any(num, axis=1)[:, None], num & (d2 == m[:, None]), alive & nan)
        r = jnp.min(jnp.where(cand, rows, big), axis=1)
        first = jnp.argmax(cand & (rows == r[:, None]), axis=1)
        return alive & (pos[None, :] != first[:, None]), jnp.where(pick == i, first, chosen)
    init = (jnp.ones(d2.shape, bool), jnp.zeros(d2.shape[:1], pos.dtype))
    return jax.lax.fori_loop(0, min(int(k), w), step, init)[1]


def nearest_in_window_jax(sorted_key, sorted_rows, start, count, query, max_distance, window, iters, metric,
                          uniform, *, k=1, argmin=True):
    """Device nearest donor: (row, far) per query among the rows of its group within ``max_distance`` in key.

    A group's rows sorted by (key, row) are ``sorted_rows[start:start + count]`` with keys ``sorted_key``
    (:func:`window_table`; pass
    count 0 for queries without a group). The search covers the first ``window`` rows with key in [query -
    max_distance, query + max_distance] (``window``: the most rows of a group within 2 max_distance in key); every
    donor within max_distance is there when the metric is at least the key difference. ``metric(ci)`` returns the
    squared distances (M, window) to the rows at sorted positions ``ci`` (negative values are clamped to 0).
    ``k=1, argmin=True``: the nearest, ties to the lowest row; otherwise the k nearest by (distance, row), one picked by
    ``min(floor(u m), m - 1)``, m = min(k, count). ``far``: the pick is farther than max_distance (Python float),
    beyond the window, or the group is empty. ``iters`` as :func:`segment_searchsorted_jax` for the largest group.
    """
    import jax.numpy as jnp
    lo = segment_searchsorted_jax(sorted_key, start, start + count, query - max_distance, "left", iters)
    hi = segment_searchsorted_jax(sorted_key, start, start + count, query + max_distance, "right", iters)
    idx = lo[:, None] + jnp.arange(window)
    inwin = idx < hi[:, None]
    ci = jnp.clip(idx, 0, sorted_key.shape[0] - 1)
    d2 = jnp.where(inwin, jnp.maximum(metric(ci), 0.0), jnp.inf)
    rows = sorted_rows[ci]
    if k == 1 and argmin:
        # the nearest, ties to the lowest row: the same row as the sort below without sorting the window
        d2c = jnp.min(d2, axis=1)
        tie = (d2 == d2c[:, None]) & inwin
        nearest = jnp.min(jnp.where(tie, rows, jnp.iinfo(rows.dtype).max), axis=1)
        pick = jnp.zeros_like(count)
    else:
        m = jnp.minimum(k, count)
        pick = jnp.minimum((uniform * m).astype(jnp.int64), jnp.maximum(m - 1, 0))
        chosen = ranked_pick_jax(d2, rows, jnp.minimum(pick, window - 1), k)
        d2c = jnp.take_along_axis(d2, chosen[:, None], axis=1)[:, 0]
        nearest = jnp.take_along_axis(rows, chosen[:, None], axis=1)[:, 0]
    nearest = jnp.clip(nearest, 0, sorted_rows.shape[0] - 1)
    far = ~(d2c <= max_distance * max_distance) | (pick >= window) | (count == 0)
    return nearest, far


def window_tiers(window, tiers):
    """Static plan of :func:`nearest_in_window_tiered_jax`: ``tiers`` ((fraction of the queries, window width), ...)
    with widths increasing and below ``window`` and fractions summing to less than 1; the rest of the queries take the
    full window. Returns the validated tuple of (fraction, width)."""
    out, total, last = [], 0.0, 0
    for frac, width in tiers:
        frac, width = float(frac), int(width)
        if not (0.0 < frac < 1.0) or not (last < width < int(window)):
            raise ValueError(f"window tiers need fractions in (0, 1) and increasing widths below {window}: {tiers}")
        total += frac
        last = width
        out.append((frac, width))
    if not out or total >= 1.0:
        raise ValueError(f"window tiers need at least one tier and fractions summing below 1: {tiers}")
    return tuple(out)


def nearest_in_window_tiered_jax(sorted_key, sorted_rows, start, count, query, max_distance, window, iters, metric,
                                 tiers, *, diagnostics=False):
    """:func:`nearest_in_window_jax` with ``k=1, argmin=True`` (the nearest, ties to the lowest row), computed in
    tiers of shorter windows: the same (row, far) for every query.

    A query needs the first ``min(hi - lo, window)`` rows of its window (the rows with key within ``max_distance``).
    The queries are sorted by that need; with ``tiers`` (:func:`window_tiers`: (fraction, width), ...) the first
    ``ceil(fraction M)`` queries of the order take the first tier's width, the next the second's, and the rest the
    full ``window``. If any query of a tier needs more than its width, the whole call takes the full window instead
    (``lax.cond``), so the result never depends on the plan; with need-sorted tiers the work is about
    sum(fraction x width) + rest x window instead of M x window. ``metric(ci, qi)`` returns the squared distances
    (len(qi), width) of queries ``qi`` (indices into the M queries) to the rows at sorted positions ``ci``; the
    tiers are exact only if it gives an element the same value whatever the block's shape (elementwise arithmetic does;
    a backend that contracts multiply-adds differently per shape could break ties). ``diagnostics=True`` (static) also
    returns ``fits``: True when the tiers were taken, False for the full-window fallback."""
    import jax
    import jax.numpy as jnp
    plan = window_tiers(window, tiers)
    M = query.shape[0]
    lo = segment_searchsorted_jax(sorted_key, start, start + count, query - max_distance, "left", iters)
    hi = segment_searchsorted_jax(sorted_key, start, start + count, query + max_distance, "right", iters)
    need = jnp.minimum(hi - lo, window)
    big = jnp.iinfo(sorted_rows.dtype).max

    def block(qi, width):
        lo_b, hi_b = lo[qi], hi[qi]
        idx = lo_b[:, None] + jnp.arange(width)
        inwin = idx < hi_b[:, None]
        ci = jnp.clip(idx, 0, sorted_key.shape[0] - 1)
        d2 = jnp.where(inwin, jnp.maximum(metric(ci, qi), 0.0), jnp.inf)
        rows = sorted_rows[ci]
        d2c = jnp.min(d2, axis=1)
        tie = (d2 == d2c[:, None]) & inwin
        return jnp.min(jnp.where(tie, rows, big), axis=1), d2c

    sizes, a = [], 0
    for frac, width in plan:
        n = min(int(np.ceil(frac * M)), M - a)
        sizes.append((a, n, width))
        a += n
    sizes.append((a, M - a, int(window)))
    if M == 0:   # no queries: nothing to tier (and no blocks to concatenate)
        nearest, d2c = block(jnp.arange(0), int(window))
        far = ~(d2c <= max_distance * max_distance) | (count == 0)
        return (nearest, far, jnp.array(False)) if diagnostics else (nearest, far)
    order = jnp.argsort(need, stable=True)
    fits = jnp.array(True)
    for a, n, width in sizes[:-1]:
        if n:
            fits &= need[order[a + n - 1]] <= width

    def tiered(_):
        parts = [block(order[a:a + n], width) for a, n, width in sizes if n]
        return tuple(jnp.zeros(M, p0.dtype).at[order].set(jnp.concatenate([p[i] for p in parts]))
                     for i, p0 in enumerate(parts[0]))

    nearest, d2c = jax.lax.cond(fits, tiered, lambda _: block(jnp.arange(M), int(window)), None)
    nearest = jnp.clip(nearest, 0, sorted_rows.shape[0] - 1)
    far = ~(d2c <= max_distance * max_distance) | (count == 0)
    return (nearest, far, fits) if diagnostics else (nearest, far)


def nearest_centered_jax(sorted_key, sorted_rows, start, count, query, max_distance, window, iters, metric, uniform,
                         *, k=1):
    """Device :func:`nearest_centered`: (row, squared distance) per query among ``min(window, count)`` rows of its
    group around it in sorted key (:func:`window_table` layout): the window is centred on the group's rows within
    ``max_distance`` of the query in key (on its insertion point when there are none) and shifted to stay inside the
    group, so a non-empty group always gives a donor, however far. With ``window`` from :func:`window_table` (the
    most rows of a group within 2 max_distance in key) every row within max_distance in key is a candidate, so, for a
    metric at least the squared key difference, the pick equals :func:`nearest_in_window_jax`'s (k nearest,
    ``argmin=False``) wherever that one is not far and ``window >= k``. ``metric(ci)`` returns the squared distances (M, window) to the rows at sorted positions ``ci``
    (negative values clamped to 0). The k nearest by (distance, row), one picked by ``min(floor(u m), m - 1)``, m =
    min(k, rows in the window). Distance inf (row clamped to a valid index) for an empty group; the caller judges
    the distance (e.g. a fallback level beyond max_distance)."""
    import jax.numpy as jnp
    lo_md = segment_searchsorted_jax(sorted_key, start, start + count, query - max_distance, "left", iters)
    hi_md = segment_searchsorted_jax(sorted_key, start, start + count, query + max_distance, "right", iters)
    n = jnp.minimum(window, count)
    lo = jnp.clip(lo_md - (window - jnp.minimum(hi_md - lo_md, window)) // 2, start, start + count - n)
    j = jnp.arange(window)
    valid = j[None, :] < n[:, None]
    ci = jnp.clip(lo[:, None] + j, 0, sorted_key.shape[0] - 1)
    d2 = jnp.where(valid, jnp.maximum(metric(ci), 0.0), jnp.inf)
    rows = sorted_rows[ci]
    m = jnp.minimum(k, n)
    pick = jnp.minimum((uniform * m).astype(jnp.int64), jnp.maximum(m - 1, 0))
    chosen = ranked_pick_jax(d2, rows, pick, k)
    d2c = jnp.take_along_axis(d2, chosen[:, None], axis=1)[:, 0]
    row = jnp.clip(jnp.take_along_axis(rows, chosen[:, None], axis=1)[:, 0], 0, sorted_rows.shape[0] - 1)
    return row, jnp.where(count > 0, d2c, jnp.inf)


def gather_rows_jax(offsets, donor, capacity):
    """:func:`gather_rows` into a static ``capacity`` of pattern rows. Returns (query row, source row, valid, donor
    clamped to >= 0, overflow = rows beyond the capacity); rows past the total have source 0 and valid False."""
    import jax.numpy as jnp
    ok = donor >= 0
    d = jnp.maximum(donor, 0)
    length = jnp.where(ok, offsets[d + 1] - offsets[d], 0)
    end = jnp.cumsum(length)
    total = end[-1]
    i = jnp.arange(capacity)
    row = jnp.clip(jnp.searchsorted(end, i, side="right"), 0, length.shape[0] - 1)
    valid = i < total
    src = offsets[d[row]] + i - (end[row] - length[row])
    src = jnp.where(valid, src, 0)
    return row, src, valid, d, jnp.maximum(total - capacity, 0)


def _vectors_jax(v):
    import jax.numpy as jnp
    v = jnp.asarray(v)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"vectors must have shape (N, 3), not {v.shape}")
    if not jnp.issubdtype(v.dtype, jnp.floating):
        raise TypeError(f"vectors must be floating (float32 or float64), not {v.dtype}")
    return v


def rotate_z_jax(vectors, angle):
    """:func:`rotate_z` on device arrays, in the vectors' floating dtype (float32 or float64; integer vectors are
    refused rather than rotated in integers)."""
    import jax.numpy as jnp
    vectors = _vectors_jax(vectors)
    a = jnp.broadcast_to(jnp.asarray(angle, vectors.dtype), vectors.shape[:1])
    c, s = jnp.cos(a), jnp.sin(a)
    return jnp.stack((c * vectors[:, 0] - s * vectors[:, 1], s * vectors[:, 0] + c * vectors[:, 1], vectors[:, 2]),
                     axis=1)


def symmetric_transfer_jax(vectors, donor_angle, query_angle, scalars=(), shifts=()):
    """:func:`symmetric_transfer` on device arrays: each vector array in its own floating dtype, the turn angle
    computed in that dtype; each scalar plus its shift in the scalar's dtype."""
    import jax.numpy as jnp
    if len(scalars) != len(shifts):
        raise ValueError(f"{len(scalars)} scalars but {len(shifts)} shifts")
    for x in scalars:
        if not jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating):
            raise TypeError(f"scalars must be floating (float32 or float64), not {jnp.asarray(x).dtype}")
    out_v = []
    for v in map(_vectors_jax, vectors):
        turn = jnp.asarray(query_angle, v.dtype) - jnp.asarray(donor_angle, v.dtype)
        out_v.append(rotate_z_jax(v, turn))
    return tuple(out_v), tuple(jnp.asarray(x) + jnp.asarray(d, jnp.asarray(x).dtype) for x, d in zip(scalars, shifts))
