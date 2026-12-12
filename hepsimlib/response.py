"""Binned conditional response: tail-dense inverse CDFs, a Gaussian copula and empirical pools (docs/response.md).

Ported from the Mu2e fast simulation's tracker reco response (mu2e-fastsim tracker/trkfastsim/recoresp). A response
table holds, per bin of the truth that drives a detector's response, the distribution of K quantities (residuals
reco - truth, fit-quality outputs, ...). Two ways to draw them, both kept here:

  * marginals and a Gaussian copula: each quantity's inverse CDF on a fixed probability grid (``qnodes``, denser in
    both tails), and the Cholesky factor of the correlation of the quantities' normal scores. A draw takes K
    correlated standard normals, maps them to uniforms (``copula_uniforms``) and each uniform through its inverse
    CDF (``sample``);
  * an empirical pool: the reference rows of the bin themselves (``pool_*`` arrays), one row drawn per event
    (``pool_pick``). It keeps any tail dependence the Gaussian copula cannot.

Build side (host, NumPy): ``qnodes``, ``icdf``, ``normal_scores``, ``copula``, ``widen`` (the first of a list of
growing selections with enough entries), ``pool_bins`` (per-bin pools of at most a given size, empty bins borrowing
the nearest filled one), ``binned_fraction`` (a flag fraction per bin relative to a reference, e.g. a survival curve)
and ``nearest_filled``. Draw side: ``node``, ``interp_index``, ``sample``, ``copula_uniforms``,
``pool_pick`` and their ``*_jax`` twins, which compute with the dtype of their inputs (float32 or float64) and give
the same values as the NumPy functions for the same uniforms and normals. Knobs: ``interpolate`` (two tables built on
the same bins at two values of a continuous knob, mixed at a fraction w) and ``at_knob`` (a grid of such tables).

The tables are plain arrays; what they are binned in, which quantities they hold and how a detector uses the drawn
values stay with the caller. The bin axes and manifests are the library core's (hepsimlib.library).
"""
from __future__ import annotations

import numpy as np

NQ = 129                    # default number of inverse-CDF nodes
POOL_SEED = 20261109        # default seed of the pool mixture of ``interpolate``
TOP = 1.000001              # node indices are clipped to [0, nq - TOP] (in float32 that bound rounds to nq - 1,
                            # so i is also capped at nq - 2: i + 1 is always a node)


def qnodes(nq=NQ):
    """Probabilities of the inverse-CDF nodes: 0.5 (1 - cos(pi k / (nq - 1))), denser in both tails."""
    return 0.5 * (1.0 - np.cos(np.pi * np.arange(nq) / (nq - 1)))


def icdf(v, nq=NQ):
    """Inverse CDF of the sample v at ``qnodes(nq)``: linear between the order statistics at (i - 0.5) / m, clamped
    to the smallest and largest values outside them."""
    v = np.sort(np.asarray(v, float))
    m = len(v)
    if m == 0:
        raise ValueError("icdf needs at least one value")
    pp = (np.arange(m) + 0.5) / m
    return np.interp(qnodes(nq), pp, v)


def normal_scores(v):
    """Normal scores of v: its ranks (ties broken by position) mapped to standard-normal quantiles at (r + 0.5) / n."""
    from scipy.special import ndtri
    r = np.argsort(np.argsort(v, kind="stable"), kind="stable")
    return ndtri((r + 0.5) / len(v))


def copula(rows, ridge=1e-6):
    """Cholesky factor of the correlation of the normal scores of the columns of rows [m, K] (with ``ridge`` added to
    the diagonal); the identity for fewer than three rows. Undefined correlations (a constant column) count as 0."""
    rows = np.asarray(rows)
    K = rows.shape[1]
    if len(rows) < 3:
        return np.eye(K)
    z = np.stack([normal_scores(rows[:, k]) for k in range(K)], 1)
    c = np.corrcoef(z, rowvar=False)
    c = np.where(np.isfinite(c), c, 0.0)
    np.fill_diagonal(c, 1.0)
    return np.linalg.cholesky(c + ridge * np.eye(K))


def widen(selections, minimum):
    """Index of the first selection (boolean masks of growing width) with at least ``minimum`` entries; the last one
    when none has. The index is the fallback level a sparse bin records."""
    last = len(selections) - 1
    if last < 0:
        raise ValueError("widen needs at least one selection")
    return next(k for k, s in enumerate(selections) if np.sum(s) >= minimum or k == last)


def nearest_filled(filled):
    """Index of the nearest filled bin of each bin (itself when filled; the lower one on a tie) from a boolean mask
    of the filled bins. ValueError when none is filled."""
    nz = np.flatnonzero(filled)
    if not len(nz):
        raise ValueError("nearest_filled needs at least one filled bin")
    return nz[np.argmin(np.abs(nz[None, :] - np.arange(len(filled))[:, None]), axis=1)]


def pool_bins(key, edges, pool_max, *, seed=1, borrow=True):
    """Per-bin pools of the rows of a key: (start, count, rows, empty). Each row goes to its bin of ``edges`` (values
    outside the edges clipped to the end bins); a bin keeps at most ``pool_max`` rows, a uniform subsample
    (``np.random.default_rng(seed).choice(..., replace=False)``, sorted; the bins drawn in order). ``rows`` (int64)
    holds the kept row indices bin by bin, bin k at ``rows[start[k]:start[k] + count[k]]``; ``empty`` marks the bins
    without rows. With ``borrow`` an empty bin takes the start and count of the nearest filled bin
    (:func:`nearest_filled`), so no count is 0. ValueError when every bin is empty (no rows)."""
    edges = np.asarray(edges)
    nb = len(edges) - 1
    b = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, nb - 1)
    rng = np.random.default_rng(seed)
    start, count, idx, total = np.zeros(nb, np.int64), np.zeros(nb, np.int64), [], 0
    for k in range(nb):
        rows = np.flatnonzero(b == k)
        if len(rows) > pool_max:
            rows = np.sort(rng.choice(rows, pool_max, replace=False))
        start[k], count[k] = total, len(rows)
        total += len(rows)
        idx.append(rows)
    empty = count == 0
    if empty.all():
        raise ValueError("pool_bins: every bin is empty")
    if borrow:
        src = nearest_filled(~empty)
        start, count = start[src], count[src]
    return start, count, np.concatenate(idx), empty


def binned_fraction(flags, x, edges, *, mask=None, reference=1.0, cap=1.0):
    """Fraction of the flagged rows per bin of x, over ``reference``, at most ``cap`` (None: no cap): (fraction
    float64, counts int64). Bins are [edges[k], edges[k + 1]); rows outside the edges or outside ``mask`` are not
    counted. An empty bin takes the value of the nearest filled bin (:func:`nearest_filled`). A NaN fraction (a
    reference of 0 or NaN) becomes ``cap`` (Python ``min``); with ``cap=None`` such a bin counts as empty and takes its
    neighbour's value. ValueError when every bin is empty or the mask does not match the flags. Example: a survival
    curve, the hit fraction per bin of a time over the hit fraction well inside."""
    flags, edges = np.asarray(flags, bool), np.asarray(edges)
    m0 = np.ones(flags.shape, bool) if mask is None else np.asarray(mask, bool)
    if m0.shape != flags.shape:
        raise ValueError("binned_fraction: mask and flags differ in shape")
    nb = len(edges) - 1
    xb = np.searchsorted(edges, x, side="right") - 1
    frac = np.full(nb, np.nan)
    counts = np.zeros(nb, np.int64)
    for k in range(nb):
        m = m0 & (xb == k)
        counts[k] = m.sum()
        if m.any():
            f = flags[m].mean() / reference
            frac[k] = f if cap is None else min(cap, f)
    if np.isnan(frac).all():
        raise ValueError("binned_fraction: every bin is empty")
    return frac[nearest_filled(~np.isnan(frac))], counts


# ---- draws (NumPy) ----------------------------------------------------------------------------------------------

def node(u, nq):
    """Fractional node index of the probability u on the ``qnodes(nq)`` grid."""
    return (nq - 1) * np.arccos(np.clip(1.0 - 2.0 * u, -1.0, 1.0)) / np.pi


def interp_index(u, nq):
    """(i, w): the node below the probability u (int64, at most nq - 2) and the weight of the node above it."""
    f = np.clip(node(u, nq), 0.0, nq - TOP)
    i = np.minimum(f.astype(np.int64), nq - 2)
    return i, f - i


def sample(table, index, u):
    """Inverse-CDF draw: ``table[*index, :]`` holds the inverse CDF on the node grid (its last axis); index is a tuple
    of integer arrays selecting each draw's row (broadcast with u), u the uniforms. Linear between nodes."""
    i, w = interp_index(u, table.shape[-1])
    index = tuple(index)
    return table[(*index, i)] * (1 - w) + table[(*index, i + 1)] * w


def copula_uniforms(chol, normals):
    """Correlated uniforms [K, n] from the Cholesky factors chol [n, K, K] of each draw's bin and independent standard
    normals [n, K]."""
    from scipy.special import ndtr
    return ndtr(np.einsum("nij,nj->in", chol, normals))


def pool_pick(start, count, idx, u):
    """Row of the pool drawn by each uniform u: the bin's pool is ``idx[start:start + count]`` (start, count already
    gathered per draw); an empty pool gives its first slot, clamped to the last row of idx, which is a row of another
    bin: mask draws of bins with count == 0. Integer picks follow the rounding of u * count, here in float64 when
    count is an integer array (in the dtype of u on the device), so a float32 device pick can differ by one row from
    a float64 one at a k / count boundary. ``idx=None``: the pooled rows are
    stored bin by bin themselves (:func:`pool_bins` rows applied to the per-row arrays); the slot ``start + pick`` is
    returned, not clamped (an empty pool's slot ``start`` may be past the last row)."""
    j = start + np.minimum((u * count).astype(np.int64), np.maximum(count - 1, 0))
    if idx is None:
        return j
    return idx[np.minimum(j, len(idx) - 1)]


# ---- draws (JAX twins) ------------------------------------------------------------------------------------------

def node_jax(u, nq):
    """:func:`node` on device arrays (the dtype of u)."""
    import jax.numpy as jnp
    return (nq - 1) * jnp.arccos(jnp.clip(1.0 - 2.0 * u, -1.0, 1.0)) / jnp.pi


def interp_index_jax(u, nq):
    """:func:`interp_index` on device arrays: (i int32, w in the dtype of u)."""
    import jax.numpy as jnp
    f = jnp.clip(node_jax(u, nq), 0.0, nq - TOP)
    i = jnp.minimum(f.astype(jnp.int32), nq - 2)
    return i, f - i


def sample_jax(table, index, u):
    """:func:`sample` on device arrays."""
    i, w = interp_index_jax(u, table.shape[-1])
    index = tuple(index)
    return table[(*index, i)] * (1 - w) + table[(*index, i + 1)] * w


def copula_uniforms_jax(chol, normals):
    """:func:`copula_uniforms` on device arrays."""
    import jax.numpy as jnp
    import jax.scipy.special as jsp
    return jsp.ndtr(jnp.einsum("nij,nj->in", chol, normals))


def pool_pick_jax(start, count, idx, u):
    """:func:`pool_pick` on device arrays: the pick within the pool is int32, the slot takes the dtype of ``start``;
    ``idx=None`` returns the slot as there."""
    import jax.numpy as jnp
    j = start + jnp.minimum((u * count).astype(jnp.int32), jnp.maximum(count - 1, 0))
    if idx is None:
        return j
    return idx[jnp.clip(j, 0, idx.shape[0] - 1)]


# ---- knobs ------------------------------------------------------------------------------------------------------

POOL_LAYOUT = ("pool_idx", "pool_start", "pool_count")


def mix_pools(lo, hi, w, rng, *, rows=("pool_res",)):
    """The pools of the mixture (1 - w) lo + w hi, bin by bin: a resample of both pools of each bin (round(w n) rows
    of hi, the rest of lo, n the two pools' sizes together, each pool cycled through a permutation when it is drawn
    more often than it has rows). lo and hi hold ``pool_idx`` (rows of the per-row arrays ``rows``, bin by bin) and
    ``pool_start``, ``pool_count`` (per bin, any shape). Returns the per-row arrays (lo's rows then hi's) and the
    new pool_idx (int32), pool_start, pool_count. Even at w = 0 a bin's pool is a resample (n rows, so some of lo's
    rows repeat), and a bin whose lo pool is empty takes hi's rows at every w."""
    na = len(lo[rows[0]])
    out = {k: np.concatenate([lo[k], hi[k]]) for k in rows}
    shape = np.shape(lo["pool_start"])
    ls, lc = np.reshape(lo["pool_start"], -1), np.reshape(lo["pool_count"], -1)
    hs, hc = np.reshape(hi["pool_start"], -1), np.reshape(hi["pool_count"], -1)
    idx, start, count, total = [], np.zeros_like(ls), np.zeros_like(lc), 0
    for b in range(len(ls)):
        a = lo["pool_idx"][ls[b]:ls[b] + lc[b]]
        c = hi["pool_idx"][hs[b]:hs[b] + hc[b]] + na
        n = len(a) + len(c)
        kb = int(round(w * n)) if len(c) else 0
        ka = n - kb if len(a) else 0
        kb = n - ka
        pick = [x[rng.permutation(len(x))[np.arange(k) % len(x)]] for x, k in ((a, ka), (c, kb)) if k]
        ix = np.sort(np.concatenate(pick)) if pick else np.zeros(0, np.int64)
        start[b], count[b] = total, len(ix)
        total += len(ix)
        idx.append(ix)
    out["pool_idx"] = np.concatenate(idx).astype(np.int32) if idx else np.zeros(0, np.int32)
    out["pool_start"], out["pool_count"] = start.reshape(shape), count.reshape(shape)
    return out


def interpolate(lo, hi, w, *, linear, same=(), maximum=(), drop=(), rows=("pool_res",), seed=POOL_SEED):
    """The response at a fraction w in [0, 1] between two tables (dicts of arrays) built on the same bins at two
    values of a continuous knob. ``linear`` keys are mixed linearly, (1 - w) lo + w hi, in float64 (a key missing
    from lo is skipped); ``same`` keys must be equal in both (the bins, the node grid); ``maximum`` keys take the
    elementwise maximum (a fallback level); ``drop`` keys are left out (a provenance hash that no longer applies);
    every other key is lo's. Mixing Cholesky factors linearly does not keep L L^T a correlation matrix: between
    strongly different correlations its diagonal falls below 1 and the copula normals narrow (rho = +0.8 against
    -0.8 at w = 0.5 gives a second row (0, 0.6)); use it between nearby knob values. When lo has pools (``rows[0]`` and
    the POOL_LAYOUT arrays), both must, and the pools become the mixture (:func:`mix_pools`, a fixed-seed resample)."""
    w = float(w)
    if not 0.0 <= w <= 1.0:
        raise ValueError("w must be in [0, 1]")
    for k in same:
        if not np.array_equal(lo[k], hi[k]):
            raise ValueError(f"tables differ in {k}: not built on the same events and bins")
    if any((k in lo) != (k in hi) for k in rows):
        raise ValueError("both tables need the same pool kind")
    out = {k: v for k, v in lo.items() if k not in drop}
    for k in linear:
        if k in lo:
            out[k] = (1.0 - w) * np.asarray(lo[k], float) + w * np.asarray(hi[k], float)
    for k in maximum:
        out[k] = np.maximum(lo[k], hi[k])
    if rows[0] not in lo:
        return out
    out.update(mix_pools(lo, hi, w, np.random.default_rng(seed), rows=tuple(k for k in rows if k in lo)))
    return out


def at_knob(grid, value, interpolate):
    """The response at a knob value from tables on a grid {knob value: table}: the grid table itself at a grid value,
    else ``interpolate(lo, hi, w)`` of the two neighbouring tables. Outside the grid's span: ValueError."""
    if not grid:
        raise ValueError("at_knob needs a non-empty grid")
    xs = sorted(float(x) for x in grid)
    v = float(value)
    if not xs[0] <= v <= xs[-1]:
        raise ValueError(f"knob value {v} outside the grid [{xs[0]}, {xs[-1]}]")
    tab = {float(k): t for k, t in grid.items()}
    if v in tab:
        return tab[v]
    k = int(np.searchsorted(xs, v))
    lo, hi = xs[k - 1], xs[k]
    return interpolate(tab[lo], tab[hi], (v - lo) / (hi - lo))
