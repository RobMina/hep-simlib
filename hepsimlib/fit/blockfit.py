"""Fits with many small nuisance blocks: a shared parameter vector and independent per-block nuisances.

The objective is a sum over blocks (events, tracks, channels) that share the parameters ``theta`` [p] and each carry
their own nuisances ``nu_b`` [m]::

    f(theta, nu) = sum_b f_b(theta, nu_b),        nu [B, m]

A block's nuisances enter only its own term, so the Hessian (or the Gauss-Newton matrix) is block-arrow: a dense
``theta`` block ``H_tt`` [p, p], the couplings ``H_tn`` [B, p, m] and the block diagonal ``H_nn`` [B, m, m]. Every
Newton step and every covariance eliminates the blocks by the Schur complement, so the cost grows linearly with B.
:mod:`hepsimlib.fit.channels` is the special case of per-channel gains and offsets with closed-form profiling; this
module takes any block structure and any per-block dimension ``m``.

- :func:`block_terms`: the NLL, its gradient and the exact Hessian blocks of a JAX scalar function, from ``p + m``
  forward-over-reverse Hessian-vector products. The ``m`` columns of every block come from ``m`` products: a
  tangent with component ``a`` of every block's nuisances set to one gives, in block ``b``, column ``a`` of
  ``H_nn[b]``, because the blocks do not couple. The ``theta`` columns give ``H_tt`` and ``H_tn``.
- :func:`jax_objective`: ``terms`` and ``value`` callables of a JAX function for :func:`fit_blocks` (jitted once,
  evaluated in float32 or float64, accumulated in float64 on the host).
- :func:`gauss_newton_terms`, :func:`gauss_newton_objective`: the generalized Gauss-Newton matrix of an objective
  ``outer(inner(theta, nu), theta, nu)`` whose expensive map ``inner`` is differentiated only once (forward
  Jacobian-vector products) and whose cheap ``outer`` exactly twice. Use it when the second derivatives of ``inner``
  are not to be trusted: piecewise-linear tables (no curvature between their knots, none of the kinks'), boundary
  terms built with ``stop_gradient`` (exact first derivatives whose own derivative is not the function's), or a
  model whose residual-weighted curvature makes the exact Hessian indefinite far from the optimum.
- :func:`fit_blocks`: Levenberg-Marquardt-damped Newton (or Gauss-Newton, with a ``terms`` that returns the Fisher
  information) on ``(theta, nu)`` jointly, with Schur elimination of the blocks, held parameters (``fixed``) and held
  nuisances (``fixed_blocks``) kept bit for bit, non-finite rollback, and the covariance of ``theta`` with the
  nuisances marginalised (``hepsimlib.fit.fisher.profile_blocks``) at the end.

The caller guarantees the block structure: a term that mixes two blocks' nuisances makes :func:`block_terms` wrong
(its ``H_nn`` would sum the cross terms into the diagonal blocks). :func:`check_block_terms` compares with the dense
Hessian on a small problem.
"""
from dataclasses import dataclass, field

import numpy as np

from . import _backend as B
from .channels import ChannelBlocks
from .fisher import profile_blocks
from .optimize import _fixed_mask, _quiet

BlockTerms = ChannelBlocks
"""NLL, gradients ``g_t`` [p], ``g_n`` [B, m] and the block-arrow matrix ``H_tt``, ``H_tn``, ``H_nn`` (float64)."""


def _tangent_hvp(fn):
    import jax
    import jax.numpy as jnp

    grad = jax.grad(lambda theta, nu: jnp.sum(fn(theta, nu)), argnums=(0, 1))

    @jax.jit
    def hvp(theta, nu, vt, vn):
        return jax.jvp(grad, (theta, nu), (vt, vn))

    @jax.jit
    def value(theta, nu):
        return fn(theta, nu)

    return hvp, value


def block_terms(fn, theta, nu, *, dtype=np.float64, _compiled=None):
    """Exact NLL, gradient and block-arrow Hessian of the JAX function ``fn(theta [p], nu [B, m])`` at a point.

    ``fn`` returns the NLL, or its terms per block [B] (summed in float64 on the host, which keeps a float32 NLL
    precise enough to compare trial points). ``theta`` and ``nu`` are cast to ``dtype`` (float32 or float64; float64 needs ``jax_enable_x64``) and the
    products run at the highest matmul precision; the returned blocks are float64 NumPy, ``H_tt`` and ``H_nn``
    symmetrised. Cost: one value and ``p + m`` Hessian-vector products (forward over reverse)."""
    import jax.numpy as jnp

    d = B.check_dtype(dtype, "rev")
    hvp, value = _compiled if _compiled is not None else _tangent_hvp(fn)
    th = jnp.asarray(np.asarray(theta, np.float64).astype(d))
    nu = np.asarray(nu, np.float64)
    if nu.ndim != 2:
        raise ValueError("nu must be [B, m]")
    n = jnp.asarray(nu.astype(d))
    p, (Bn, m) = th.shape[0], nu.shape
    zt, zn = jnp.zeros_like(th), jnp.zeros_like(n)
    H_tt = np.zeros((p, p))
    H_tn = np.zeros((Bn, p, m))
    H_nn = np.zeros((Bn, m, m))
    g_t = g_n = None
    with B.highest_precision():
        f = float(np.sum(B.host64(value(th, n))))
        for j in range(p):
            (gt, gn), (dt, dn) = hvp(th, n, zt.at[j].set(1), zn)
            H_tt[:, j] = B.host64(dt)
            H_tn[:, j, :] = B.host64(dn)
            if g_t is None:
                g_t, g_n = B.host64(gt), B.host64(gn)
        for a in range(m):
            (gt, gn), (_, dn) = hvp(th, n, zt, zn.at[:, a].set(1))
            H_nn[:, :, a] = B.host64(dn)
            if g_t is None:
                g_t, g_n = B.host64(gt), B.host64(gn)
    H_tt = 0.5 * (H_tt + H_tt.T)
    H_nn = 0.5 * (H_nn + H_nn.transpose(0, 2, 1))
    return BlockTerms(f, g_t, g_n, H_tt, H_tn, H_nn)


def jax_objective(fn, *, dtype=np.float64):
    """``(terms, value)`` for :func:`fit_blocks` from the JAX function ``fn(theta, nu)`` (the NLL or its per-block
    terms): ``terms(theta, nu)`` the exact :func:`block_terms`, ``value(theta, nu)`` the NLL (float, summed in float64).
    Compiled once for the shapes of the first call."""
    import jax.numpy as jnp

    d = B.check_dtype(dtype, "rev")
    compiled = _tangent_hvp(fn)

    def terms(theta, nu):
        return block_terms(fn, theta, nu, dtype=d, _compiled=compiled)

    def value(theta, nu):
        with B.highest_precision():
            return float(np.sum(B.host64(compiled[1](jnp.asarray(np.asarray(theta, np.float64).astype(d)),
                                                     jnp.asarray(np.asarray(nu, np.float64).astype(d))))))

    return terms, value


def _bdot(a, b):
    """Per-block dot products [B] of two [B, ...] float64 NumPy arrays."""
    return np.sum((a * b).reshape(a.shape[0], -1), axis=1)


def _gn_compiled(inner, outer):
    import jax
    import jax.numpy as jnp

    grad_outer = jax.grad(lambda z, theta, nu: jnp.sum(outer(z, theta, nu)), argnums=(0, 1, 2))

    @jax.jit
    def column(theta, nu, vt, vn):
        z, zdot = jax.jvp(inner, (theta, nu), (vt, vn))
        g, w = jax.jvp(grad_outer, (z, theta, nu), (zdot, vt, vn))
        return zdot, g, w

    @jax.jit
    def value(theta, nu):
        return outer(inner(theta, nu), theta, nu)

    return column, value


def gauss_newton_terms(inner, outer, theta, nu, *, dtype=np.float64, _compiled=None):
    """NLL, exact gradient and the generalized Gauss-Newton block-arrow matrix of
    ``f(theta, nu) = sum_b outer(z, theta, nu)_b`` with ``z = inner(theta, nu)``.

    ``inner(theta [p], nu [B, m]) -> z`` [B, ...]: block ``b`` of ``z`` depends on ``theta`` and ``nu[b]`` only.
    ``outer(z, theta, nu) -> [B]``: the per-block NLL, block ``b`` a function of ``z[b]``, ``theta`` and ``nu[b]``.
    The matrix is ``A^T H_o A`` with ``A`` the Jacobian of ``(z, theta, nu)`` in ``(theta, nu)`` and ``H_o`` the
    exact Hessian of ``outer`` in ``(z, theta, nu)``: the Hessian without the term ``sum_i dOuter/dz_i d2z_i``, the
    curvature of ``inner`` itself. It equals the Hessian where ``inner`` is linear, and is positive semi-definite where
    ``outer`` is convex. Cost: one value and ``p + m`` forward passes of ``inner`` (Jacobian-vector products, no
    reverse mode through it), each followed by a Hessian-vector product of ``outer``. Float32 or float64 as
    :func:`block_terms`."""
    import jax.numpy as jnp

    d = B.check_dtype(dtype, "fwd")
    column, value = _compiled if _compiled is not None else _gn_compiled(inner, outer)
    th = jnp.asarray(np.asarray(theta, np.float64).astype(d))
    nu = np.asarray(nu, np.float64)
    if nu.ndim != 2:
        raise ValueError("nu must be [B, m]")
    n = jnp.asarray(nu.astype(d))
    p, (Bn, m) = th.shape[0], nu.shape
    zt, zn = jnp.zeros_like(th), jnp.zeros_like(n)
    with B.highest_precision():
        f = float(np.sum(B.host64(value(th, n))))
        cols = [column(th, n, zt.at[j].set(1), zn) for j in range(p)] + \
               [column(th, n, zt, zn.at[:, a].set(1)) for a in range(m)]
    zd = [B.host64(c[0]) for c in cols]                      # to the host once: [B, ...] each
    gz, gt, gn = (B.host64(x) for x in cols[0][1])
    g_t = np.array([np.sum(_bdot(gz, zd[k])) for k in range(p)]) + gt
    g_n = np.stack([_bdot(gz, zd[p + a]) for a in range(m)], axis=1) + gn
    H_tt = np.zeros((p, p))
    H_tn = np.zeros((Bn, p, m))
    H_nn = np.zeros((Bn, m, m))
    for j in range(p):
        wz, wt, wn = (B.host64(x) for x in cols[j][2])
        for k in range(p):
            H_tt[k, j] = np.sum(_bdot(zd[k], wz)) + wt[k]
        for a in range(m):
            H_tn[:, j, a] = _bdot(zd[p + a], wz) + wn[:, a]
    for a in range(m):
        wz, wn = B.host64(cols[p + a][2][0]), B.host64(cols[p + a][2][2])
        for c in range(m):
            H_nn[:, c, a] = _bdot(zd[p + c], wz) + wn[:, c]
    H_tt = 0.5 * (H_tt + H_tt.T)
    H_nn = 0.5 * (H_nn + H_nn.transpose(0, 2, 1))
    return BlockTerms(f, g_t, g_n, H_tt, H_tn, H_nn)


def gauss_newton_objective(inner, outer, *, dtype=np.float64):
    """``(terms, value)`` for :func:`fit_blocks` with :func:`gauss_newton_terms` (compiled once for the shapes of
    the first call): Gauss-Newton steps on ``outer(inner(theta, nu), theta, nu)``. ``value`` as
    :func:`jax_objective`'s; the covariance at the end is the inverse Gauss-Newton matrix (the Fisher information of
    the fitted model at zero residuals)."""
    import jax.numpy as jnp

    d = B.check_dtype(dtype, "fwd")
    compiled = _gn_compiled(inner, outer)

    def terms(theta, nu):
        return gauss_newton_terms(inner, outer, theta, nu, dtype=d, _compiled=compiled)

    def value(theta, nu):
        with B.highest_precision():
            return float(np.sum(B.host64(compiled[1](jnp.asarray(np.asarray(theta, np.float64).astype(d)),
                                                     jnp.asarray(np.asarray(nu, np.float64).astype(d))))))

    return terms, value


def check_block_terms(fn, theta, nu, *, dtype=np.float64):
    """Largest absolute difference between :func:`block_terms` and the dense ``jax.hessian`` of ``fn`` (small
    problems only): a test that ``fn`` has the block structure."""
    import jax
    import jax.numpy as jnp

    d = B.check_dtype(dtype, "rev")
    bt = block_terms(fn, theta, nu, dtype=d)
    nu = np.asarray(nu, np.float64)
    Bn, m = nu.shape
    p = np.size(theta)

    def flat(x):
        return jnp.sum(fn(x[:p], x[p:].reshape(Bn, m)))

    x = jnp.asarray(np.r_[np.asarray(theta, np.float64), nu.ravel()].astype(d))
    with B.highest_precision():
        H = B.host64(jax.hessian(flat)(x))
    Hd, _ = bt.dense()
    return float(np.max(np.abs(H - Hd)))


@dataclass
class BlockFitResult:
    theta: np.ndarray
    nu: np.ndarray                     # [B, m]
    nll: float
    converged: bool
    iterations: int
    rejected_steps: int
    message: str
    fixed: np.ndarray                  # [p] bool
    fixed_blocks: np.ndarray           # [B, m] bool
    decrement: float
    cov: object = None                 # [p, p] theta covariance with the nuisances marginalised (zero where fixed)
    cov_blocks: object = None          # [B, m, m] each block's marginal covariance (zero where held)
    terms: object = None               # BlockTerms at the optimum
    history: list = field(default_factory=list)


def _held(fixed_blocks, shape):
    if fixed_blocks is None:
        return np.zeros(shape, bool)
    f = np.asarray(fixed_blocks, bool)
    if f.shape == (shape[1],):
        f = np.broadcast_to(f, shape)
    if f.shape != shape:
        raise ValueError(f"fixed_blocks must have shape {shape} or ({shape[1]},)")
    return f.copy()


_ABS_FLOOR = 1e-10                     # curvature="abs": eigenvalues at least this times the largest |eigenvalue|


def _abs_eig(H, info=None):
    """Symmetric ``H`` [..., n, n] with its eigenvalues replaced by their absolute values (at least ``_ABS_FLOOR``
    times the largest of each matrix, or than 1 for a zero matrix): positive definite; a matrix that already is stays
    as it was, bit for bit. ``info`` (a dict): ``info["negative"]`` set True when an eigenvalue is below minus that
    floor (negative curvature, not a flat direction or rounding)."""
    w, V = np.linalg.eigh(0.5 * (H + np.swapaxes(H, -1, -2)))
    bad = ~np.all(w > 0, axis=-1)
    if not np.any(bad):
        return H
    a = np.abs(w)
    amax = a.max(axis=-1, keepdims=True)
    floor = _ABS_FLOOR * np.where(amax > 0, amax, 1.0)
    if info is not None and np.any(w < -floor):
        info["negative"] = True
    a = np.maximum(a, floor)
    return np.where(bad[..., None, None], np.einsum("...ij,...j,...kj->...ik", V, a, V), H)


def _damped(bt, free, nfree, lam, curvature="as-is", info=None):
    """Free pieces: H_tt [pf, pf], H_tn [B, pf, m], H_nn [B, m, m] with held nuisances as identity rows, H_nn damped,
    and the damping of H_tt [pf] (``"as-is"``: already added to H_tt; ``"abs"``: not, the caller adds it to the Schur
    complement after its eigenvalue modification). ``D`` is the positive diagonal of the unmodified matrix
    (``curvature="abs"``: each H_nn block with the absolute values of its eigenvalues, then the damping)."""
    Htt = bt.H_tt[np.ix_(free, free)]
    Htn = np.where(nfree[:, None, :], bt.H_tn[:, free, :], 0.0)
    m = bt.H_nn.shape[1]
    eye = np.eye(m)
    Hnn = np.where(nfree[:, :, None] & nfree[:, None, :], bt.H_nn, 0.0) + np.where(~nfree, 1.0, 0.0)[:, :, None] * eye
    dn = np.einsum("baa->ba", Hnn).copy()
    if curvature == "abs":
        Hnn = _abs_eig(Hnn, info)
    ddt = np.zeros(Htt.shape[0])
    if lam:
        dt = np.diag(Htt).copy()
        dt[~(dt > 0)] = 1.0
        ddt = lam * dt
        if curvature != "abs":
            Htt = Htt + lam * np.diag(dt)
        dn[~(dn > 0)] = 1.0
        Hnn = Hnn + lam * np.where(nfree, dn, 0.0)[:, :, None] * eye
    return Htt, Htn, Hnn, ddt


def _schur_step(bt, free, nfree, lam, curvature="as-is", info=None):
    """Newton step (dt [pf], dn [B, m]) and the decrement 0.5 g^T H^-1 g; raises LinAlgError when not positive
    definite (``curvature="abs"``: the blocks and the undamped Schur complement with absolute eigenvalues, then the
    damping; ``info["negative"]`` set True where either had negative curvature)."""
    Htt, Htn, Hnn, ddt = _damped(bt, free, nfree, lam, curvature, info)
    L = np.linalg.cholesky(Hnn)
    gn = np.where(nfree, bt.g_n, 0.0)
    Linv = np.linalg.inv(L)
    Hinv = np.einsum("bji,bjk->bik", Linv, Linv)
    K = np.einsum("bpk,bkl->bpl", Htn, Hinv)                 # H_tn H_nn^-1
    S = Htt - np.einsum("bpk,bqk->pq", K, Htn)
    gt = bt.g_t[free] - np.einsum("bpk,bk->p", K, gn)
    if gt.size:
        S = 0.5 * (S + S.T)
        if curvature == "abs":
            S = _abs_eig(S, info) + np.diag(ddt)
        Ls = np.linalg.cholesky(S)
        dt = -np.linalg.solve(Ls.T, np.linalg.solve(Ls, gt))
    else:
        dt = gt
    dn = -np.einsum("bkl,bl->bk", Hinv, gn + np.einsum("bpk,p->bk", Htn, dt))
    dn = np.where(nfree, dn, 0.0)
    dec = 0.5 * float(np.einsum("bk,bkl,bl->", gn, Hinv, gn)) + (-0.5 * float(gt @ dt) if gt.size else 0.0)
    return dt, dn, dec


def fit_blocks(terms, value, theta0, nu0, *, fixed=None, fixed_blocks=None, max_iter=100, tol=1e-10,
               damping=1e-3, damping_up=10.0, damping_down=0.3, max_reject=40, value_noise=0.0, covariance=True,
               callback=None, curvature="as-is"):
    """Minimise ``value(theta, nu)`` over the free ``theta`` and ``nu`` (module docstring).

    ``terms(theta, nu) -> BlockTerms`` (exact Hessian from :func:`block_terms`, or a Gauss-Newton matrix);
    ``value(theta, nu) -> float``. ``theta0`` [p], ``nu0`` [B, m]. ``fixed`` [p] mask or indices and
    ``fixed_blocks`` [B, m] or [m] mask: held at their start values, bit for bit. Steps solve the damped system
    ``(H + lam D) delta = -g`` by Schur elimination of the blocks (``D`` the positive diagonal of ``H``); a trial whose
    value is not finite or not lower, or whose system is not positive definite, is rejected and ``lam`` raised.
    Converged when the Newton decrement ``0.5 g^T H^-1 g`` (the predicted NLL decrease) is at most ``tol``, or at most
    ``value_noise``, the rounding noise of the NLL (a float32 forward: a smaller decrease cannot be verified; take
    about ``eps(dtype) * sum |per-block NLL|``). A fit whose trials are all rejected while the decrement is within
    ``10 * value_noise`` also counts as converged (at the noise). ``decrement`` and each ``history`` entry's
    ``decrement`` are the Newton decrement at the point before that step; ``res.decrement`` on convergence is the
    one at the returned point. ``curvature="abs"``: every step (and the decrement) uses the matrix whose ``H_nn``
    blocks and whose undamped Schur complement have the absolute values of their eigenvalues (a positive definite
    matrix equal to ``H`` where ``H`` is positive definite; Nocedal and Wright's eigenvalue modification), damped after
    the modification with ``D`` from the unmodified diagonal: a step that a direction of negative curvature would make
    indefinite still descends at small damping, where ``"as-is"`` (default) rejects it and raises the damping (``D``
    the diagonal of an indefinite matrix can then hold the step to the cheapest directions for many iterations). A
    decrement below ``tol`` where the matrix has negative curvature (a saddle or a maximum: the gradient vanishes) is
    not convergence: the fit stops there with ``converged`` False. The covariance is the unmodified matrix's. With
    ``covariance``, ``cov`` is the inverse of the Schur complement at the optimum (``theta`` covariance with the
    nuisances marginalised) and ``cov_blocks`` the blocks' marginal covariances (None where the matrix is not positive
    definite)."""
    theta = np.array(theta0, np.float64, copy=True).reshape(-1)
    nu = np.array(nu0, np.float64, copy=True)
    if nu.ndim != 2:
        raise ValueError("nu0 must be [B, m]")
    if curvature not in ("as-is", "abs"):
        raise ValueError("curvature must be 'as-is' or 'abs'")
    p = theta.size
    held = _fixed_mask(fixed, p)
    free = ~held
    hb = _held(fixed_blocks, nu.shape)
    nfree = ~hb
    bt = terms(theta, nu)
    if not (np.isfinite(bt.nll) and np.all(np.isfinite(bt.g_t)) and np.all(np.isfinite(bt.g_n))):
        raise ValueError("the start point has a non-finite NLL or gradient")
    lam = float(damping)
    history, rejected, consecutive = [], 0, 0
    converged, message, dec, it = False, "maximum iterations reached", np.inf, 0
    for it in range(1, max_iter + 1):
        info = {}
        try:
            _, _, dec = _schur_step(bt, free, nfree, 0.0, curvature, info)
        except np.linalg.LinAlgError:
            dec = np.inf
        if dec <= max(tol, value_noise):
            if info.get("negative"):
                message = "Newton decrement below tol at negative curvature (a saddle or a maximum)"
            else:
                converged = True
                message = "Newton decrement below tol" if dec <= tol else "Newton decrement below the noise"
            it -= 1
            break
        accepted = False
        while consecutive < max_reject:
            try:
                dt, dn, _ = _schur_step(bt, free, nfree, lam, curvature)
                ok = np.all(np.isfinite(dt)) and np.all(np.isfinite(dn))
            except np.linalg.LinAlgError:
                ok = False
            if ok:
                trial = theta.copy()
                trial[free] += dt
                tnu = np.where(nfree, nu + dn, nu)     # held nuisances bit for bit (also -0.0)
                with _quiet():
                    ft = value(trial, tnu)
                if np.isfinite(ft) and ft < bt.nll:
                    with _quiet():
                        tb = terms(trial, tnu)
                    if np.isfinite(tb.nll) and all(np.all(np.isfinite(x)) for x in tb[1:]):
                        accepted = True
                        break
            rejected += 1
            consecutive += 1
            lam = max(lam * damping_up, 1e-6)        # damping = 0 still climbs after a rejection
        if not accepted:
            if value_noise > 0 and dec <= 10 * value_noise:
                converged, message = True, "no verifiable decrease: the decrement is within 10 x value_noise"
            else:
                message = "no acceptable step (damping exhausted)"
            it -= 1
            break
        consecutive = 0
        lam = max(lam * damping_down, 1e-12)
        theta, nu, bt = trial, tnu, tb
        history.append(dict(iteration=it, nll=bt.nll, decrement=dec, damping=lam))
        if callback is not None:
            callback(it, theta, nu, bt)
    res = BlockFitResult(theta, nu, float(bt.nll), converged, it, rejected, message, held, hb, float(dec),
                         terms=bt, history=history)
    if covariance:
        res.cov, res.cov_blocks = block_covariance(bt, held, hb)
    return res


def block_covariance(bt, fixed=None, fixed_blocks=None):
    """``(cov [p, p], cov_blocks [B, m, m])`` from the block-arrow matrix ``bt``: the inverse of the Schur complement
    on the free ``theta`` (zero rows and columns where held) and each block's marginal covariance; ``(None, None)``
    when a free block or the complement is not positive definite."""
    p = bt.g_t.size
    held = _fixed_mask(fixed, p)
    free = ~held
    hb = _held(fixed_blocks, bt.g_n.shape)
    try:
        S, cov_b = profile_blocks(bt.H_tt[np.ix_(free, free)], bt.H_tn[:, free, :], bt.H_nn, fixed_blocks=hb)
        Ls = np.linalg.cholesky(S) if S.size else S
    except np.linalg.LinAlgError:
        return None, None
    cov = np.zeros((p, p))
    if S.size:
        Li = np.linalg.inv(Ls)
        cov[np.ix_(free, free)] = Li.T @ Li
    return cov, cov_b(cov[np.ix_(free, free)])
