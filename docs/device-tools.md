# Batched fits, coincidences, binned draws and test hooks

Four small tools that simulation and reconstruction chains on a device keep rewriting. Each one has a NumPy version
for the host or a JAX version that runs under `jit` and `vmap`, or both. They are deterministic, and the caller
supplies any random numbers.

## Many small bounded fits at once (`hepsimlib.fit.batched`)

`bounded_lm_jax(model, p0, lo, hi, weights=..., lm_iterations=..., gn_iterations=...)` fits K independent models of
P parameters to N points each, padded to one shape. A pulse template per waveform or a peak per channel are typical
uses. It compiles once per (K, N, P) and has no data-dependent control flow.

- **The model** is `model(p) -> (r, J)`: the residuals `data - model` [K, N] and the model's Jacobian [K, N, P].
  Per-point weights (1 / sigma, with 0 for padding) multiply both.
- **Bounds** use Minuit's sine map, p = lo + (hi - lo) (sin u + 1) / 2, so the fit runs in the unbounded u.
- **Levenberg-Marquardt:** a fixed number of iterations, with the damping lam on the diagonal of J^T J. A step that
  lowers chi2 is taken and lam is multiplied by 0.3; otherwise lam is multiplied by 10.
- **Gauss-Newton polish:** undamped steps, each tried at the fractions 1, 1/2, 1/4 and 1/8 of the full step.
- **Result:** the parameters and chi2, the estimated distance to the minimum (edm), a convergence flag
  (edm <= 1e-3 max(chi2, 1)) and a Hessian check (the smallest J^T J eigenvalue above 1e-12 times the largest).

The fit runs in the dtype of `p0`. A caller that rejects fits near a bound compares the result with `lo` and `hi`
itself.

## k-of-n coincidences (`hepsimlib.likelihood.coincidence`)

`p_at_least_k(p, k)` gives the probability that at least k of n independent elements fire, from the per-element
probabilities p [g, n]. It uses the exact Poisson-binomial recurrence (`poisson_binomial`), with no approximation,
and `p_at_least` gives all thresholds at once. It takes NumPy (float64) or JAX (the input dtype) arrays. The
per-element probabilities typically come from `p_detect` at a threshold, combined over the readout ends of an element.

## Binned inverse-CDF draws (`hepsimlib.expected.sampling`)

`cdf_bin(cdf, row, u)` returns the first bin whose CDF reaches the supplied uniform, in the given rows of a table of
CDFs: `searchsorted(..., side="left")` per draw. Of several equal CDF values, the first wins. The search is a fixed
`T.bit_length()` halvings for all draws at once, on the host (int64 bins) and on the device (`cdf_bin_jax`, int32
bins). The comparison runs in the inputs' dtype, so a float32 table reproduces a float32 reference bit for bit.

## Test hooks (`hepsimlib.testing.pytest_plugin`, `hepsimlib.testing.sitepaths`)

The pytest plugin bounds the memory of JAX test suites and adds three test tiers:

- It clears the compilation caches after every module, and `XLA_PYTHON_CLIENT_PREALLOCATE` defaults to false.
- `@pytest.mark.slow` tests run with `--runslow`; `@pytest.mark.weekly` tests run with `--runweekly`.
- `@pytest.mark.pr_params("id", ...)` keeps only the listed parameter ids in a per-change run.

Load it with `-p hepsimlib.testing.pytest_plugin`, or import its hooks into a `conftest.py`.

`check_site_paths(root, patterns(user_name_hashes, prefixes))` lists the lines of a repository that write a site path
or a user name. User names are matched by SHA-256 of whole tokens, so the list of names is never written down. A
repository passes its own prefixes and name hashes, and its own list module in `skip_files`.
