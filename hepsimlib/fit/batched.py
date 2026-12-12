"""Batched bounded least squares on the device: many small independent fits in one fixed-shape JAX program.

For K fits of P parameters to N points each (pulse templates per waveform, a peak per channel, ...), padded to one
shape, :func:`bounded_lm_jax` runs a fixed number of Levenberg-Marquardt iterations and then Gauss-Newton polish steps
for all K at once, with no data-dependent control flow, so it compiles once per (K, N, P) and runs under ``jit`` and
``vmap``.

- **Bounds.** Each parameter lives in [lo, hi] through Minuit's sine map, p = lo + (hi - lo) (sin u + 1) / 2
  (:func:`to_external`, :func:`to_internal`); the fit runs in the unbounded internal u.
- **Model.** ``model(p) -> (r, J)`` for p [K, P]: the residuals r = data - model [K, N] and the model's Jacobian
  J = d model / d p [K, N, P] (not the residuals'). The chain rule to u and the per-point weights w [K, N] (r and J
  are multiplied by w, so w is 1 / sigma, and 0 masks padding as long as the model is finite there: 0 * inf is NaN)
  are applied here. A fixed parameter (hi == lo) is not supported (0 / 0 in the map); leave it out of p.
- **Levenberg-Marquardt.** Damping lam (start ``lam0``) times (the diagonal of J^T J plus ``ridge``) is added to J^T J:
  a step that lowers chi2 is taken and lam *= 0.3, otherwise lam *= 10, clipped to [1e-9, 1e9]. Non-finite steps
  are zeroed.
- **Gauss-Newton polish.** ``gn_iterations`` undamped steps (J^T J plus ``ridge`` times the identity), each tried at
  the fractions ``halvings`` in turn; the first that lowers chi2 is kept.
- **Result.** :class:`BatchedFit`: the parameters, chi2, the estimated distance to the minimum
  edm = 0.5 g^T (J^T J + ridge)^-1 g with g = J^T r (half of Minuit's edm for a chi2), ``converged`` (edm finite
  and <= ``edm_tolerance`` max(chi2, 1)) and ``hess_ok`` (the smallest eigenvalue of J^T J above 1e-12 times the
  largest, with ``tiny`` as the floor of the largest).

Computed in the dtype of p0 (float32 or float64; lo, hi and the weights are cast to it); a float64 fit needs
``jax_enable_x64``. Each fit is independent:
row k of the result depends only on row k of the inputs.
"""
from typing import NamedTuple

LM_DOWN, LM_UP = 0.3, 10.0
LM_RANGE = (1e-9, 1e9)
HALVINGS = (1.0, 0.5, 0.25, 0.125)


class BatchedFit(NamedTuple):
    params: object      # [K, P]
    chi2: object        # [K]
    converged: object   # [K] bool
    hess_ok: object     # [K] bool
    edm: object         # [K]


def to_external(u, lo, hi):
    """Bounded parameters from internal ones: lo + (hi - lo) (sin u + 1) / 2."""
    import jax.numpy as jnp
    return lo + (hi - lo) * (jnp.sin(u) + 1.0) * 0.5


def to_internal(p, lo, hi):
    """Internal parameters of bounded ones (the inverse of :func:`to_external` on [lo, hi]; clipped outside)."""
    import jax.numpy as jnp
    return jnp.arcsin(jnp.clip(2.0 * (p - lo) / (hi - lo) - 1.0, -1.0, 1.0))


def tiny_of(dtype):
    """Floor of the largest J^T J eigenvalue in the Hessian check: 1e-300 in float64, the dtype's tiny otherwise."""
    import numpy as np
    return 1e-300 if np.dtype(dtype) == np.float64 else float(np.finfo(dtype).tiny)


def bounded_lm_jax(model, p0, lo, hi, *, weights=None, lm_iterations, gn_iterations, lam0=1e-3, ridge=1e-12,
                   halvings=HALVINGS, edm_tolerance=1e-3, tiny=None):
    """K bounded least-squares fits at once (module docstring). p0, lo, hi [K, P]; weights [K, N] or None.

    ``lm_iterations`` and ``gn_iterations`` are Python ints (they fix the program). Returns :class:`BatchedFit`."""
    import jax.numpy as jnp
    from jax import lax

    dtype = p0.dtype
    lo, hi = jnp.asarray(lo, dtype), jnp.asarray(hi, dtype)
    if weights is not None:
        weights = jnp.asarray(weights, dtype)
    P = p0.shape[-1]
    eye = jnp.eye(P, dtype=dtype)
    tiny = tiny_of(dtype) if tiny is None else tiny

    def rj(u):
        r, J = model(to_external(u, lo, hi))
        dpdu = (hi - lo) * 0.5 * jnp.cos(u)
        J = J * dpdu[:, None, :]
        if weights is None:
            return r, J
        return r * weights, J * weights[..., None]

    def solve(M, v):
        return jnp.linalg.solve(M, v[..., None])[..., 0]

    u0 = to_internal(p0, lo, hi)
    r0, J0 = rj(u0)
    c0 = (r0 * r0).sum(1)
    lam_init = jnp.full(p0.shape[0], lam0, dtype=dtype)

    def lm(carry, _):
        u, r, J, chi2, lam = carry
        JTJ = jnp.einsum("kpi,kpj->kij", J, J)
        JTr = jnp.einsum("kpi,kp->ki", J, r)
        D = jnp.einsum("kii->ki", JTJ)
        du = solve(JTJ + lam[:, None, None] * (D[:, :, None] * eye + ridge * eye), JTr)
        du = jnp.where(jnp.isfinite(du), du, 0.0)
        un = u + du
        rn, Jn = rj(un)
        cn = (rn * rn).sum(1)
        better = cn < chi2
        u = jnp.where(better[:, None], un, u)
        r = jnp.where(better[:, None], rn, r)
        J = jnp.where(better[:, None, None], Jn, J)
        chi2 = jnp.where(better, cn, chi2)
        lam = jnp.clip(jnp.where(better, lam * LM_DOWN, lam * LM_UP), *LM_RANGE)
        return (u, r, J, chi2, lam), None

    (u, r, J, chi2, _), _ = lax.scan(lm, (u0, r0, J0, c0, lam_init), None, length=lm_iterations)

    def gn(carry, _):
        u, r, J, chi2 = carry
        JTJ = jnp.einsum("kpi,kpj->kij", J, J)
        JTr = jnp.einsum("kpi,kp->ki", J, r)
        du = solve(JTJ + ridge * eye, JTr)
        du = jnp.where(jnp.isfinite(du), du, 0.0)
        for s in halvings:
            un = u + s * du
            rn, Jn = rj(un)
            cn = (rn * rn).sum(1)
            better = cn < chi2
            u = jnp.where(better[:, None], un, u)
            r = jnp.where(better[:, None], rn, r)
            J = jnp.where(better[:, None, None], Jn, J)
            chi2 = jnp.where(better, cn, chi2)
            du = jnp.where(better[:, None], 0.0, du)
        return (u, r, J, chi2), None

    (u, r, J, chi2), _ = lax.scan(gn, (u, r, J, chi2), None, length=gn_iterations)
    JTJ = jnp.einsum("kpi,kpj->kij", J, J)
    JTr = jnp.einsum("kpi,kp->ki", J, r)
    step = solve(JTJ + ridge * eye, JTr)
    edm = 0.5 * jnp.einsum("ki,ki->k", JTr, step)
    eig = jnp.linalg.eigvalsh(JTJ)
    hess_ok = eig[:, 0] > 1e-12 * jnp.maximum(eig[:, -1], tiny)
    converged = jnp.isfinite(edm) & (edm <= edm_tolerance * jnp.maximum(chi2, 1.0))
    return BatchedFit(to_external(u, lo, hi), chi2, converged, hess_ok, edm)


__all__ = ["BatchedFit", "HALVINGS", "bounded_lm_jax", "tiny_of", "to_external", "to_internal"]
