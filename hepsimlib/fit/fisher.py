"""Fisher matrix, covariance and the Cramér-Rao bound (docs/calibration.md, 2.1).

The covariance of an efficient estimator is the inverse of the Fisher information (the Cramér-Rao bound). With
nuisance parameters, the covariance of the parameters of interest is the inverse of the Schur complement of the
nuisance block: the nuisances are marginalised, not fixed. :func:`covariance` inverts the free block of a dense
information matrix; :func:`marginal_covariance` does the Schur step for a dense nuisance block. The per-channel
(block-diagonal) case, which scales to many channels, is in :mod:`hepsimlib.fit.channels`.
:func:`mean_gauge_matrix` reports channel terms as a mean plus zero-mean terms.

Asimov forecasts (before any fit runs): :func:`poisson_information` and :func:`chain_information` assemble the expected
information of binned counts and of per-row likelihoods from Jacobians; :func:`profile_blocks` marginalises many small
nuisance blocks (one per channel) coupled to shared parameters by Schur complement, with each block's marginal
covariance; :func:`weak_directions` gives the eigen-directions the data constrain least; :func:`block_correlations` and
:func:`fixed_block_bias` measure how strongly two parameter blocks are coupled and what holding one block at a wrong
value does to the other, the inputs of a joint-versus-sequential decision (:func:`sequential_assessment`).
"""
import numpy as np

from .optimize import _fixed_mask


def covariance(info, fixed=None):
    """Inverse of the free block of ``info`` (Cholesky), zero rows/columns for fixed parameters; all NaN when the
    free block is not positive definite."""
    H = np.asarray(info, np.float64)
    p = H.shape[0]
    free = ~_fixed_mask(fixed, p)
    cov = np.zeros_like(H)
    Hf = H[np.ix_(free, free)]
    try:
        L = np.linalg.cholesky(Hf)
    except np.linalg.LinAlgError:
        return np.full_like(H, np.nan)
    Li = np.linalg.inv(L)
    cov[np.ix_(free, free)] = Li.T @ Li
    return cov


def errors(cov):
    """Standard errors: the square root of the diagonal (NaN where negative or NaN)."""
    d = np.diag(np.asarray(cov, np.float64))
    with np.errstate(invalid="ignore"):
        return np.where(d >= 0, np.sqrt(np.abs(d)), np.nan)


def correlation(cov):
    e = errors(cov)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(cov) / np.outer(e, e)


def schur_complement(H_tt, H_tn, H_nn):
    """``H_tt - H_tn H_nn^-1 H_nt`` (dense nuisance block)."""
    return H_tt - H_tn @ np.linalg.solve(H_nn, H_tn.T)


def marginal_covariance(info, interest):
    """Covariance of the parameters ``interest`` (indices or mask) with every other parameter marginalised:
    the inverse of the Schur complement of the remaining block (equal to the corresponding block of info^-1)."""
    H = np.asarray(info, np.float64)
    m = _fixed_mask(interest, H.shape[0])
    S = schur_complement(H[np.ix_(m, m)], H[np.ix_(m, ~m)], H[np.ix_(~m, ~m)])
    return covariance(S)


def transform(cov, T):
    """Covariance of ``T theta``: ``T cov T^T`` (a gauge or a change of reported parameters)."""
    T = np.asarray(T, np.float64)
    return T @ np.asarray(cov, np.float64) @ T.T


def mean_gauge_matrix(n_global, n_channels, n_kinds=2):
    """Linear map from ``(globals, terms of kind 1 per channel, ..., kind n_kinds per channel)`` to the reported
    ``(globals, mean_1, centred terms_1, ..., mean_k, centred terms_k)``: each kind of channel term (log gains, time
    offsets) is reported as its mean plus zero-mean channel terms. Shape ``(P + n_kinds, P)``,
    ``P = n_global + n_kinds * n_channels``; use with :func:`transform`.
    """
    P = n_global + n_kinds * n_channels
    T = np.zeros((P + n_kinds, P))
    T[:n_global, :n_global] = np.eye(n_global)
    mean = np.full(n_channels, 1 / n_channels)
    for k in range(n_kinds):
        r, c = n_global + k * (n_channels + 1), n_global + k * n_channels
        T[r, c:c + n_channels] = mean
        T[r + 1:r + 1 + n_channels, c:c + n_channels] = np.eye(n_channels) - mean
    return T


# ---------------------------------------------------------------------------------------------------------------------
# Asimov forecasts

def poisson_information(jac, mu):
    """Fisher information of independent Poisson counts with expectations ``mu`` [n] and Jacobian ``jac`` [n, p]
    (``d mu / d theta``): ``J^T diag(1 / mu) J``; bins with ``mu <= 0`` are skipped."""
    J = np.asarray(jac, np.float64)
    m = np.asarray(mu, np.float64)
    ok = m > 0
    Jw = J[ok] / np.sqrt(m[ok])[:, None]
    return Jw.T @ Jw


def chain_information(jac, info_rows, weights=None):
    """``sum_r w_r J_r^T I_r J_r``: per-row information ``info_rows`` [n, k, k] in row predictors, chained to the
    parameters through ``jac`` [n, k, p] (``d predictor / d theta``)."""
    J = np.asarray(jac, np.float64)
    Ir = np.asarray(info_rows, np.float64)
    if weights is not None:
        Ir = Ir * np.asarray(weights, np.float64)[:, None, None]
    return np.einsum("rkp,rkl,rlq->pq", J, Ir, J)


def profile_blocks(H_gg, H_gb, H_bb, *, fixed_blocks=None):
    """Marginalise per-block nuisances by Schur complement.

    ``H_gg`` [p, p] the shared-parameter information; ``H_gb`` [B, p, k] the coupling of each block's ``k`` nuisances
    to the shared parameters; ``H_bb`` [B, k, k] each block's own information (blocks do not couple to each other).
    Returns ``(S, cov_blocks)``: ``S = H_gg - sum_b H_gb H_bb^-1 H_bg`` (the information of the shared parameters with
    the nuisances marginalised) and ``cov_blocks(cov_g)`` -> [B, k, k], each block's marginal covariance given the
    shared covariance ``cov_g = S^-1`` (``H_bb^-1 + H_bb^-1 H_bg cov_g H_gb H_bb^-1``). ``fixed_blocks`` [B, k] bool
    holds nuisances fixed (their rows and columns drop out; their covariance is zero). A block whose free part is
    singular raises: fix its null directions or add the gauge before profiling."""
    H_gg = np.asarray(H_gg, np.float64)
    H_gb = np.asarray(H_gb, np.float64)
    H_bb = np.asarray(H_bb, np.float64)
    B, p, k = H_gb.shape
    free = np.ones((B, k), bool) if fixed_blocks is None else ~np.asarray(fixed_blocks, bool)
    eye = np.eye(k)
    # fixed nuisances: replace their rows/columns by the identity and their couplings by zero
    Hb = np.where(free[:, :, None] & free[:, None, :], H_bb, 0.0) + np.where(~free, 1.0, 0.0)[:, :, None] * eye
    Hgb = np.where(free[:, None, :], H_gb, 0.0)
    L = np.linalg.cholesky(Hb)                                      # raises on a singular free block
    Linv = np.linalg.inv(L)
    Hb_inv = np.einsum("bji,bjk->bik", Linv, Linv)
    Hb_inv = np.where(free[:, :, None] & free[:, None, :], Hb_inv, 0.0)
    K = np.einsum("bpk,bkl->bpl", Hgb, Hb_inv)                     # H_gb H_bb^-1
    Kf = K.transpose(1, 0, 2).reshape(p, B * k)                     # BLAS for the sums over blocks
    S = H_gg - Kf @ Hgb.transpose(1, 0, 2).reshape(p, B * k).T
    S = 0.5 * (S + S.T)

    def cov_blocks(cov_g):
        cov_g = np.asarray(cov_g, np.float64)
        T = (cov_g @ Kf).reshape(p, B, k)
        return Hb_inv + np.einsum("bpk,pbl->bkl", K, T)

    return S, cov_blocks


def weak_directions(info, names=None, *, scale=None, n=None):
    """Eigen-decomposition of the information in scaled units, weakest first.

    ``scale`` [p]: the unit each parameter is measured in (for example the size of a change that matters); the
    eigenvalues are then ``1 / sigma^2`` of unit-normalised combinations, so ``1 / sqrt(eigenvalue)`` is the
    standard error of each direction in those units. Default: ``1 / sqrt(diag(info))`` (each parameter's error with
    all others fixed), so the scaled information has a unit diagonal and stays defined when ``info`` is singular;
    eigenvalues far below one then mark near-degenerate combinations (zero: exactly degenerate). Parameters without
    information get scale 1.
    Returns a list of dicts ``{eigenvalue, sigma, loadings}`` (loadings: {name: component} with the components
    above 0.1 in absolute value, largest first), ``n`` of them (default all)."""
    H = np.asarray(info, np.float64)
    p = H.shape[0]
    names = [f"p{i}" for i in range(p)] if names is None else list(names)
    if scale is None:
        d = np.diag(H)
        scale = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1.0)), 1.0)
    s = np.asarray(scale, np.float64)
    Hs = H * np.outer(s, s)
    ev, V = np.linalg.eigh(0.5 * (Hs + Hs.T))
    out = []
    for j in range(p if n is None else min(n, p)):
        v = V[:, j] * np.sign(V[np.argmax(np.abs(V[:, j])), j])
        order = np.argsort(-np.abs(v))
        out.append(dict(eigenvalue=float(ev[j]), sigma=float(1 / np.sqrt(ev[j])) if ev[j] > 0 else float("inf"),
                        loadings={names[i]: float(v[i]) for i in order if abs(v[i]) > 0.1}))
    return out


def block_correlations(cov, a, b):
    """Correlations between parameter blocks ``a`` and ``b`` (index arrays or masks) of a joint covariance:
    ``[len(a), len(b)]``, and the largest absolute value."""
    rho = correlation(cov)
    ia, ib = _indices(a, rho.shape[0]), _indices(b, rho.shape[0])
    r = rho[np.ix_(ia, ib)]
    return r, float(np.nanmax(np.abs(r))) if r.size else 0.0


def fixed_block_bias(info, a, b, shift=None):
    """Bias in block ``a`` when block ``b`` is held fixed at a value off by ``shift`` [len(b)], to first order:
    ``delta_a = -H_aa^-1 H_ab shift``. Without ``shift``: the matrix ``-H_aa^-1 H_ab`` [len(a), len(b)]."""
    H = np.asarray(info, np.float64)
    ia, ib = _indices(a, H.shape[0]), _indices(b, H.shape[0])
    M = -np.linalg.solve(H[np.ix_(ia, ia)], H[np.ix_(ia, ib)])
    return M if shift is None else M @ np.asarray(shift, np.float64)


def sequential_assessment(info, a, b, *, rho_max=0.3, bias_max=0.3, names=None):
    """Joint versus sequential fitting of blocks ``a`` (fitted second, e.g. geometry) and ``b`` (fixed from a first
    fit, e.g. the response), from one joint information matrix.

    Reports the largest |correlation| between the blocks in the joint covariance; the error of ``a`` at fixed ``b``
    (sequential) and in the joint fit; and the bias a fixed ``b`` puts into ``a``, in units of the sequential error of
    ``a``: ``per_parameter`` [len(a), len(b)] for a one-sigma shift of each ``b`` parameter alone (its error from a fit
    of ``b`` at fixed ``a``), and ``propagated`` [len(a)] for ``b`` off by a draw of its own first-fit covariance
    (``sqrt(diag(M C_b M^T))``, correlations included). The rule: sequential only if every |rho| < ``rho_max`` and
    every induced bias < ``bias_max`` sequential sigma.

    ``a`` and ``b`` together must cover every parameter (marginalise or fix any other parameter first), and ``info``
    must be positive definite (fix the gauge first): both raise otherwise."""
    H = np.asarray(info, np.float64)
    p = H.shape[0]
    ia, ib = _indices(a, p), _indices(b, p)
    if len(np.intersect1d(ia, ib)) or len(np.union1d(ia, ib)) != p:
        raise ValueError("blocks a and b must partition the parameters")
    np.linalg.cholesky(0.5 * (H + H.T))                         # LinAlgError if not positive definite
    cov = covariance(H)
    _, rho = block_correlations(cov, ia, ib)
    Haa, Hbb = H[np.ix_(ia, ia)], H[np.ix_(ib, ib)]
    cov_a_seq = np.linalg.inv(Haa)
    cov_b_first = np.linalg.inv(Hbb)
    sa_seq = np.sqrt(np.diag(cov_a_seq))
    sa_joint = errors(cov)[ia]
    sb_first = np.sqrt(np.diag(cov_b_first))
    M = fixed_block_bias(H, ia, ib)
    per = np.abs(M * sb_first[None, :]) / sa_seq[:, None]
    prop = np.sqrt(np.clip(np.diag(M @ cov_b_first @ M.T), 0, None)) / sa_seq
    worst_bias = float(max(per.max(initial=0.0), prop.max(initial=0.0)))
    out = dict(max_abs_rho=rho, sigma_a_sequential=sa_seq, sigma_a_joint=sa_joint, sigma_b_first=sb_first,
               bias_per_parameter=per, bias_propagated=prop, max_bias_sigma=worst_bias,
               sequential=bool(rho < rho_max and worst_bias < bias_max), rho_max=rho_max, bias_max=bias_max)
    if names is not None:
        names = list(names)
        out["names_a"] = [names[i] for i in ia]
        out["names_b"] = [names[i] for i in ib]
    return out


def _indices(sel, p):
    sel = np.asarray(sel)
    if sel.dtype == bool:
        if sel.shape != (p,):
            raise ValueError("a mask must cover every parameter")
        return np.flatnonzero(sel)
    return sel.astype(np.int64)
