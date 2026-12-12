"""Sampled draws from tabulated distributions: the bin of a uniform in a row of tabulated CDFs.

A delay (or any binned quantity) tabulated as one CDF per row, ``cdf [R, T]`` on the bins of a fixed axis, is drawn
by inverse CDF without interpolation: the bin of the uniform u in row r is the first bin whose CDF is at least u,

    bin(r, u) = min { t : cdf[r, t] >= u }   (T where no bin reaches u),

the ``side="left"`` result of a search in the row, so the first of several equal CDF values wins. The search is a
fixed number of halvings, ``T.bit_length()``, for every draw at once: vectorised over draws on the host and
fixed-shape on the device (no per-draw loop, no data-dependent control flow), so the device twin runs under ``jit``
and ``vmap``. The uniforms are cast to the table's dtype and compared in it. The caller picks the table dtype (for
example float32 to reproduce a float32 reference) and supplies the uniforms, so no random numbers are drawn here
and the same inputs give the same bins on both backends.

The caller maps the bin to a value (a bin centre or edge, clamped to its axis) and validates the table: CDFs
non-decreasing along each row, finite, uniforms in [0, 1] (a NaN uniform gives bin 0).
"""
import numpy as np


def cdf_bin(cdf, row, u):
    """Bin index (int64) of the uniforms u in the rows ``row`` of cdf [R, T] (broadcast together); T where u is
    above the row's last value."""
    cdf = np.asarray(cdf)
    row, u = np.broadcast_arrays(np.asarray(row), np.asarray(u, dtype=cdf.dtype))
    T = cdf.shape[1]
    lo = np.zeros(row.shape, dtype=np.int64)
    hi = np.full(row.shape, T, dtype=np.int64)
    for _ in range(T.bit_length()):
        mid = (lo + hi) // 2
        less = cdf[row, np.minimum(mid, T - 1)] < u
        active = lo < hi
        lo = np.where(active & less, mid + 1, lo)
        hi = np.where(active & ~less, mid, hi)
    return lo


def cdf_bin_jax(cdf, row, u):
    """:func:`cdf_bin` on device arrays (int32 bins); cdf must have a static shape."""
    import jax.numpy as jnp
    row, u = jnp.broadcast_arrays(jnp.asarray(row), jnp.asarray(u, dtype=cdf.dtype))
    T = cdf.shape[1]
    lo = jnp.zeros(row.shape, dtype=jnp.int32)
    hi = jnp.full(row.shape, T, dtype=jnp.int32)
    for _ in range(T.bit_length()):
        mid = (lo + hi) // 2
        less = cdf[row, jnp.minimum(mid, T - 1)] < u
        active = lo < hi
        lo = jnp.where(active & less, mid + 1, lo)
        hi = jnp.where(active & ~less, mid, hi)
    return lo


__all__ = ["cdf_bin", "cdf_bin_jax"]
