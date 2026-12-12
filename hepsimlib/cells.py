"""Per-(event, channel) cells of energy-deposit steps on the device: energy sums and energy-weighted times.

Ported from the Mu2e fast simulation's parametric calorimeter response (mu2e-fastsim calo/calofastsim/param_response).
A cell is the set of kept steps of one channel (a crystal, a bar, a pad) in one event; a cell-level response (a
pooled table, a parametrisation) then draws one outcome per cell from its energy E and time T. With a core window the
cell is its main deposit only: the steps within the window of the energy-weighted median step time, so a late or
early deposit of the channel does not shift its time.

JAX only (imported when called), with 64-bit types enabled (``jax_enable_x64``): the cell keys are int64 and the sums
float64 whatever the input dtypes. Fixed shapes, so the function runs under ``jax.jit`` with ``n_channels``,
``n_cells`` and ``core_window`` static.
"""
from __future__ import annotations


def segment_cells_jax(event, channel, energy, time, keep, n_channels, n_cells, core_window=None):
    """Per-cell sums of the kept steps: (ok, event, channel, E, T, overflow). The cell slots [n_cells] are sorted by
    (event, channel); a slot is ok when it holds a cell with E > 0 (event and channel 0, T 0 otherwise); overflow is
    the number of cells past n_cells (dropped, the last in key order).

    ``core_window=None``: E and T are the energy and energy-weighted time of all the cell's steps. With a window (in
    the unit of ``time``) they are those of the steps within ``core_window`` of the cell's energy-weighted median
    step time (the first step in time at which the cell's cumulative energy reaches half its total).

    One sort of the steps by (cell key, time) gives the cells (contiguous segments), their count and the median; the
    sums run over the sorted segments."""
    import jax
    import jax.numpy as jnp
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("segment_cells_jax needs 64-bit types (jax_enable_x64) for its int64 cell keys")
    big = jnp.iinfo(jnp.int64).max
    k = jnp.where(keep, event.astype(jnp.int64) * n_channels + channel.astype(jnp.int64), big)
    t = time.astype(jnp.float64)
    order = jnp.argsort(k, stable=True) if core_window is None else jnp.lexsort((t, k))
    ks, es, ts = k[order], energy.astype(jnp.float64)[order], t[order]
    valid = ks != big
    new = valid & jnp.concatenate([jnp.ones(1, bool), ks[1:] != ks[:-1]])
    seg = jnp.cumsum(new) - 1                         # cell rank of each sorted step
    distinct = jnp.sum(new)
    found = valid & (seg < n_cells)
    sg = jnp.where(found, seg, n_cells)               # non-decreasing: found steps first, in cell order
    ukey = jnp.full(n_cells + 1, big, jnp.int64).at[jnp.where(new & found, seg, n_cells)].set(ks)[:n_cells]

    def ssum(v):
        return jax.ops.segment_sum(v, sg, num_segments=n_cells + 1, indices_are_sorted=True)[:n_cells]

    ef = jnp.where(found, es, 0.0)
    E = ssum(ef)
    if core_window is None:
        ET = ssum(ef * ts)
    else:
        # the energy-weighted median: the first step (in time) where the cell's cumulative energy reaches half
        sc = jnp.minimum(sg, n_cells - 1)
        cum = jnp.cumsum(ef)
        base = jax.ops.segment_min(jnp.where(found, cum - ef, jnp.inf), sg, num_segments=n_cells + 1,
                                   indices_are_sorted=True)[:n_cells]
        at_med = found & (cum - base[sc] >= 0.5 * E[sc])
        t_med = jax.ops.segment_min(jnp.where(at_med, ts, jnp.inf), sg, num_segments=n_cells + 1,
                                    indices_are_sorted=True)[:n_cells]
        ec = jnp.where(found & (jnp.abs(ts - t_med[sc]) <= core_window), ef, 0.0)
        E, ET = ssum(ec), ssum(ec * ts)
    ok = (ukey != big) & (E > 0)
    T = jnp.where(ok, ET / jnp.where(E > 0, E, 1.0), 0.0)
    return ok, jnp.where(ok, ukey // n_channels, 0), jnp.where(ok, ukey % n_channels, 0), E, T, \
        jnp.maximum(distinct - n_cells, 0)
