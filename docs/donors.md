# Donor libraries (`hepsimlib.donors`)

A donor library keeps whole recorded patterns, for example every energy deposit of a calorimeter shower or every
step of a component trial, one row per recorded entry, and draws one of them per query. Nothing is rescaled or
interpolated: a query gets a recorded pattern, placed at the query by the caller. Ported from the Mu2e fast
simulation's calorimeter shower libraries (whole-shower binned draws and the nearest-donor rule).

## Layout

Per library row: group labels (for example species, face, disk), cell indices (bins of the entry features) and
scalar keys. The pattern rows of library row `r` are `offsets[r]:offsets[r + 1]` of flat pattern arrays (CSR).

## Cells and the cell draw

- `cell_index(edges, v)`: clipped bin index and an out-of-range flag with a **closed upper edge** (`v == edges[-1]`
  is inside, in the last bin). `hepsimlib.library.axes.domain_codes` counts `v >= edges[-1]` as ABOVE; a library
  keeps the convention it was built with.
- `occupied_cells(labels)`: the occupied label rows in `np.unique` order, and per occupied cell its library rows in
  ascending order (`order`, `starts`, `counts`).
- `nearest_cell(occupied, group, cells)`: the nearest occupied cell of the query's group by squared bin-index
  distance, ties to the first occupied cell; -1 when the group is empty. A device library tabulates it per group
  over the whole cell grid.
- `cell_draw(order, start, count, u)`: `order[start + floor(u count)]`, no clamp (mask empty cells).
- `key_pool(rows, key, query, k)`: within a cell with at least k rows, the k rows nearest the query in a scalar
  key, ties by row, sorted by row; the caller draws among them with the same uniform.

## Nearest donors

- `nearest_rows(metric, n, rows, k, u)`: among fixed candidate rows, the k nearest by a caller's squared-distance
  metric, ties by row, one picked by `min(floor(u m), m - 1)`; chunked.
- `nearest_by_group(query_group, library_group, metric, k, u, max_distance)`: the same per group, with a `far` flag
  when the pick is farther than `max_distance` or the group is empty.

The metric is the caller's (for example an entry-point distance that counts a lattice symmetry). The device twin
`nearest_in_window_jax` searches only the rows of the query's group within `max_distance` in key, which is exact when
the metric is at least the squared key difference; `window_table` builds its sorted rows, group starts and window.
`nearest_centered_jax` (host rule `nearest_centered`) takes the same table and the same window but always returns a
donor for a non-empty group: its window is centred on the group's rows within `max_distance` in key (on the query's
insertion point when there are none), so within `max_distance` it picks what `nearest_in_window_jax` picks (for a
metric at least the squared key difference), and beyond
it the nearest candidates, with their distance, in place of a uniform draw from the group.

`nearest_in_window_tiered_jax` gives exactly what `nearest_in_window_jax` gives with `k=1, argmin=True`, but does less
work when most queries need far fewer rows than the window. It sorts the queries by need (the rows of their window
within `max_distance`) and lets the first fractions of that order search shorter windows (`window_tiers`: (fraction,
width), ...); if any query needs more than its tier's width, the call falls back to the full window (`lax.cond`), so
the plan changes only the speed. `diagnostics=True` also returns whether the tiers were taken. The metric must give an
element the same value whatever the block's shape (plain elementwise arithmetic does).

Both device twins rank a window's candidates by (distance, row) with `ranked_pick_jax` (`nearest_in_window_jax` with
`k=1, argmin=True` takes the minimum directly). For k up to `SELECT_MAX_K` (32) it selects the k nearest in k passes
over the window instead of sorting it: the position is the one `jnp.lexsort((rows, d2))` ranks pick-th (JAX's float
order: -0.0 equal to 0.0, NaN last), at a cost of about k x window instead of a sort. On one CPU core, with 1,024 candidates and k = 8, the sort alone took about 270 us per query; with
the selection a whole draw (search, metric, ranking and pick) runs 2.8 times (float32) and 1.9 times (float64) faster.

## Gathers

`gather_rows(offsets, donors)` returns the per-query offsets, the query of each gathered row and its source row;
`gather_rows_jax` does the same into a static capacity and counts the overflow. `frame(direction)` gives right-handed
frames with z along each direction, for patterns stored in their incident frame.

## Transfers

A transfer library (manifest kind `transfer`) keeps, per donor, a component's entrance state and what came out: an
exit flag (the passage reached the exit surface, or ended inside: absorbed, lost through a wall, turned back) and the
exit state (position, momentum, time). A query is matched to donors in the entrance keys (`nearest_by_group`,
`nearest_in_window_jax`) and gets one donor's whole outcome, so the exit quantities keep their correlations.

When the component is symmetric under rotations about an axis, the entrance azimuth about that axis need not be a
key:

- `rotate_z(vectors, angle)` / `rotate_z_jax`: (N, 3) vectors rotated about the frame's z axis, per row.
- `symmetric_transfer(vectors, donor_angle, query_angle, scalars, shifts)` / `symmetric_transfer_jax`: every
  vector array of the donor's outcome turned by `query_angle - donor_angle`, and each scalar plus its shift (a time
  offset, an energy difference between query and donor). Vectors are not rescaled: keeping a momentum consistent with a
  shifted energy is the caller's. Store each donor in its own entrance-azimuth frame at build
  time (`rotate_z(v, -phi)`) and draw with `donor_angle` 0.

The symmetry is an assumption of the caller, not of the library: name it in the manifest `assumptions` and test it
(for example the exit rate and spectra in azimuth sectors, against the full transport). The device twins compute in
the vectors' dtype, float32 or float64; the host functions in float64.

## Backends and reproducibility

The index `*_jax` twins (`cell_index_jax`, `cell_draw_jax`, `segment_searchsorted_jax`, `key_pool_jax`,
`nearest_in_window_jax`, `gather_rows_jax`) need JAX with x64, and with the same float64 uniforms they give the same
donors as the host functions. `rotate_z_jax` and `symmetric_transfer_jax` need no x64 and refuse integer inputs. Random
numbers are drawn by the caller, so the draw order (one array per call, per group, or per batch key) stays the caller's.
`segment_searchsorted_jax` runs its bisection steps in a `fori_loop` (fast to compile inside large fused programs) or
unrolled (`unroll=True`); both give the same indices.
