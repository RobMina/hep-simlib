# Binned conditional response (`hepsimlib.response`)

A parametric response layer for any detector: per bin of the truth that drives the response (for example the
number of hits a track left and its dip angle at the detector entry), the distribution of K quantities (residuals
reco - truth, fit-quality outputs) measured on a reference sample where the full reconstruction ran. A fast event
looks up its bin and draws its K quantities. Ported from the Mu2e fast simulation's tracker reco response.

## Two draws

**Marginals with a Gaussian copula.** Each quantity's inverse CDF is stored on a fixed probability grid
`qnodes(nq) = 0.5 (1 - cos(pi k / (nq - 1)))`, which is denser in both tails (default nq = 129). `icdf(v, nq)` is linear
between the order statistics placed at (i - 0.5) / m and clamped outside them. The dependence between the quantities is
the Gaussian copula of their normal scores: `copula(rows)` is the Cholesky factor of their correlation, with a 1e-6
ridge, and the identity below three rows. A draw maps K independent standard normals through the bin's factor to
correlated uniforms (`copula_uniforms`). Each uniform then goes through its inverse CDF (`sample`), linearly between
nodes.

**Empirical pools.** The bin keeps its reference rows themselves: `pool_idx` holds rows of a per-row array, bin by
bin, located by `pool_start` and `pool_count`. A draw takes one row (`pool_pick`), so the K quantities come from one
reference event. This keeps the tail dependence that a Gaussian copula loses. For example, a momentum outlier of a
track fit usually comes with off-cut geometry.

`pool_bins(key, edges, pool_max, seed=...)` builds such pools from one key per reference row (values outside the
edges go to the end bins): each bin keeps at most `pool_max` rows, a uniform subsample drawn with
`np.random.default_rng(seed)` bin by bin, sorted. It returns `(start, count, rows, empty)`; `rows` (int64, bin by bin)
can serve as `pool_idx` or select the per-row arrays themselves, so that the pooled rows are stored bin by bin. An
empty bin borrows the start and count of the nearest filled bin (`nearest_filled`, the lower one on a tie) unless
`borrow=False`; `empty` records which bins did. `pool_pick(start, count, None, u)` draws from rows stored bin by bin:
it returns the slot itself, unclamped.

`binned_fraction(flags, x, edges, mask=..., reference=..., cap=1.0)` is the fraction of flagged rows per bin of x over
a reference fraction, capped (a survival or efficiency curve relative to a plateau). Bins are half-open, rows outside
the edges are not counted, and an empty bin takes the nearest filled bin's value.

**Sparse bins** widen at build time. `widen(selections, minimum)` returns the first of a list of growing selections
(the bin, then its neighbours, then a row of bins, then everything) that has enough entries. The index is the
fallback level a table records, which `hepsimlib.library.domain.DomainCounter` counts at run time.

## Backends

The draw functions have JAX twins: `node_jax`, `interp_index_jax`, `sample_jax`, `copula_uniforms_jax`,
`pool_pick_jax`. They compute in the dtype of their inputs (float32 or float64) with int32 indices. For the same
uniforms and normals they give the NumPy values to rounding (a float32 pool pick can differ by one row at a
k / count boundary). An empty pool's pick is a row of another bin: mask draws of bins with `pool_count == 0`. The random
numbers themselves (a NumPy Generator or a JAX key and its streams) are the caller's.

## Continuous knobs

Tables built on the same reference events and bins at two values of a continuous knob (a threshold scale, say) can be
mixed. `interpolate(lo, hi, w, linear=..., same=..., maximum=..., drop=..., rows=...)` does three things:

- mixes efficiencies, inverse CDFs and copula factors linearly;
- takes the maximum of the fallback levels;
- replaces the pools by a fixed-seed resample of both pools of each bin, round(w n) rows from `hi` (`mix_pools`).

`at_knob(grid, value, interpolate)` picks the two neighbouring tables of a grid. Outside the grid it refuses.

Two limits of the mixture. Linear mixing of Cholesky factors is not a correlation matrix between strongly different
correlations: the diagonal of L L^T falls below 1 and the copula normals narrow (rho = +0.8 against -0.8 at w = 0.5
gives a second row (0, 0.6)), so mix nearby knob values. The pools are a resample even at w = 0 (some rows repeat), and
a bin whose `lo` pool is empty takes `hi`'s rows at every w.

## What stays with the caller

Which truth the bins are in and their edges, which quantities a table holds, how the drawn values are added to the
event's truth, and any selection applied to them. The tables are plain arrays, stored and checked as libraries of the
library core (`hepsimlib.library.store`, with axes from `hepsimlib.library.axes`).
