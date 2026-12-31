"""Censored per-crossing likelihood: seen or silent, with fitted widths (docs/calibration.md, 2.3).

For every expected crossing of a channel (a track through a scintillator bar, a source event in a crystal) the data
say either *seen*, with a selected pulse of charge ``q`` and time ``t``, or *silent*. A likelihood that uses only
the seen pulses is biased wherever the selection cuts into the response. Here a silent crossing contributes the
probability of missing it, and the widths are parameters.

Response model of one crossing, given five predictors (from any forward: an analytic surrogate, or the expected
response of a table library, :mod:`hepsimlib.expected`)::

    log q      ~ Normal(mu_logq, sigma_q)
    t | log q  ~ Normal(mu_t - walk * (log q - logq_ref), sigma_t)

with ``sigma = exp(log_sigma)``. The selection keeps ``log q >= log_threshold`` and ``t_lo <= t <= t_hi``.

- seen: ``-log`` of the joint density of ``(log q, t)``;
- silent: ``-log P(miss)``. ``(log q, t)`` is bivariate normal: with ``X = (log q - mu_logq) / sigma_q`` and
  ``Y = (t - c) / s``, where ``c = mu_t - walk (mu_logq - logq_ref)`` and ``s^2 = walk^2 sigma_q^2 + sigma_t^2``,
  the correlation is ``rho = -walk sigma_q / s``. Then
  ``P(miss) = Phi(a) + P(X >= a, Y < L) + P(X >= a, Y > U)``, three non-negative terms with no cancellation. The
  two orthant probabilities come from Genz's bivariate-normal algorithm (A. Genz, Statistics and Computing 14
  (2004) 251-260), reimplemented here for NumPy and JAX. They are accurate to about 1e-15 absolute, so the miss
  probability is exact at double precision: no quadrature over the charge.

The value runs in NumPy (float64, SciPy) or JAX (the input dtype, differentiable). ``grad=True`` returns the
analytic gradient with respect to the five predictors, ``[n, 5]`` in the order of :class:`CrossingPrediction`, in
either backend. It comes from the closed-form derivatives of the bivariate normal and is the exact derivative of the
value. The caller chains it to its own parameters, for example per-channel gains on ``mu_logq`` and offsets on
``mu_t``.

:func:`censored_information` is the expected (Fisher) information of one crossing in the five predictors and the log
threshold, ``E[score score^T]`` under the model itself: the information an Asimov forecast chains to its parameters.
It too runs in either backend (JAX: the input dtype, jit-safe), so a fit on an accelerator keeps it on the device.
"""
from typing import NamedTuple

import numpy as np

from ._special import backend, floating

LOG_SQRT_2PI = float(0.5 * np.log(2 * np.pi))   # Python floats: weakly typed in JAX
PREDICTORS = ("mu_logq", "mu_t", "log_sigma_q", "log_sigma_t", "walk")
_GL_X, _GL_W = np.polynomial.legendre.leggauss(20)
CLIP = 38.0     # |h|, |k| beyond this are infinite for every probability here


class CrossingPrediction(NamedTuple):
    """The five predictors per crossing (arrays or scalars, broadcast) and the walk reference log charge."""
    mu_logq: object
    mu_t: object
    log_sigma_q: object
    log_sigma_t: object
    walk: object = 0.0
    logq_ref: object = 0.0


class Selection(NamedTuple):
    """The frozen pulse selection per crossing: log charge threshold and time window (infinite bounds allowed)."""
    log_threshold: object
    t_lo: object
    t_hi: object


def bvn_upper(h, k, r):
    """P(X > h, Y > k) for a standard bivariate normal with correlation ``r`` (|r| < 1), NumPy or JAX.

    Genz's algorithm: a 20-point Gauss-Legendre rule over the correlation for |r| < 0.925 (Drezner-Wesolowsky), and
    the expansion about |r| = 1 with a Gauss-Legendre correction otherwise; both are evaluated and selected
    elementwise, so the function is jit- and grad-safe."""
    b = backend(h, k, r)
    h, k, r = floating(b, h, k, r)
    xp = b.xp
    h, k = xp.clip(h, -CLIP, CLIP), xp.clip(k, -CLIP, CLIP)
    dt = h.dtype
    x = xp.asarray(1 + _GL_X, dt)          # nodes on (0, 2)
    w = xp.asarray(_GL_W, dt)
    tp = float(2 * np.pi)
    hk = h * k
    # |r| < 0.925
    hs = (h * h + k * k) / 2
    asr = xp.arcsin(r) / 2
    sn = xp.sin(asr[..., None] * x)
    low = xp.sum(w * xp.exp((sn * hk[..., None] - hs[..., None]) / (1 - sn * sn)), axis=-1) * asr / tp \
        + b.ndtr(-h) * b.ndtr(-k)
    # |r| >= 0.925 (computed with safe values everywhere, selected below)
    big = xp.abs(r) >= 0.925
    rr = xp.where(big, r, 0.95)
    kk = xp.where(rr < 0, -k, k)
    hk2 = h * kk
    as_ = (1 - rr) * (1 + rr)
    a = xp.sqrt(as_)
    bs = (h - kk) ** 2
    asr2 = -(bs / as_ + hk2) / 2
    c = (4 - hk2) / 8
    d = (12 - hk2) / 80
    t1 = xp.where(asr2 > -100, a * xp.exp(xp.maximum(asr2, -100.0)) * (1 - c * (bs - as_) * (1 - d * bs) / 3
                                                                       + c * d * as_ * as_), 0.0)
    bpos = bs > 0
    bb = xp.sqrt(xp.where(bpos, bs, 1.0))
    bb = xp.where(bpos, bb, 0.0)
    sp = float(np.sqrt(tp)) * b.ndtr(-bb / a)
    t2 = xp.where(hk2 > -100, xp.exp(-xp.clip(hk2, -100.0, 100.0) / 2) * sp * bb * (1 - c * bs * (1 - d * bs) / 3), 0.0)
    bvn = t1 - t2
    ah = a / 2
    xs = (ah[..., None] * x) ** 2
    asr3 = -(bs[..., None] / xs + hk2[..., None]) / 2
    sp3 = 1 + c[..., None] * xs * (1 + 5 * d[..., None] * xs)
    rs = xp.sqrt(1 - xs)
    ep = xp.exp(-(hk2[..., None] / 2) * xs / (1 + rs) ** 2) / rs
    term = xp.where(asr3 > -100, xp.exp(xp.maximum(asr3, -100.0)) * (sp3 - ep), 0.0)
    bvn = (ah * xp.sum(w * term, axis=-1) - bvn) / tp
    pos = bvn + b.ndtr(-xp.maximum(h, kk))
    lneg = xp.where(h < 0, b.ndtr(kk) - b.ndtr(h), b.ndtr(-h) - b.ndtr(-kk))
    neg = xp.where(h >= kk, -bvn, lneg - bvn)
    high = xp.where(rr > 0, pos, neg)
    return xp.clip(xp.where(big, high, low), 0.0, 1.0)


def _bvn_upper_grad(h, k, r, b=None):
    """Partial derivatives of :func:`bvn_upper` in h, k and r (closed form; NumPy or JAX, ``b`` the backend)."""
    b = backend(h, k, r) if b is None else b
    xp = b.xp
    q = xp.sqrt((1 - r) * (1 + r))
    ph = xp.exp(-0.5 * h * h - LOG_SQRT_2PI)
    pk = xp.exp(-0.5 * k * k - LOG_SQRT_2PI)
    dh = -ph * b.ndtr((r * h - k) / q)
    dk = -pk * b.ndtr((r * k - h) / q)
    dr = xp.exp(-(h * h - 2 * r * h * k + k * k) / (2 * q * q)) / (float(2 * np.pi) * q)
    return dh, dk, dr


def _prepare(pred, sel, seen, logq, t):
    b = backend(*pred, *sel, logq, t)
    arrs = floating(b, *pred, *sel, logq, t)
    shape = np.broadcast_shapes(*(tuple(np.shape(a)) for a in arrs), np.shape(seen))
    arrs = [b.xp.broadcast_to(a, shape) for a in arrs]
    s = b.xp.broadcast_to(b.xp.asarray(seen), shape)
    if s.dtype != bool:
        raise ValueError("seen must be boolean")
    return b, arrs[:6], arrs[6:9], s, arrs[9], arrs[10]


def _miss_parts(b, mq, mt, sq, st, walk, ref, lthr, lo, hi):
    xp = b.xp
    a = (lthr - mq) / sq
    c = mt - walk * (mq - ref)
    s = xp.sqrt((walk * sq) ** 2 + st ** 2)
    rho = -walk * sq / s
    Lp = xp.clip((lo - c) / s, -CLIP, CLIP)
    Up = xp.clip((hi - c) / s, -CLIP, CLIP)
    B1 = bvn_upper(a, -Lp, -rho)       # P(X >= a, Y < L)
    B2 = bvn_upper(a, Up, rho)         # P(X >= a, Y > U)
    p_miss = b.ndtr(a) + B1 + B2
    return p_miss, dict(a=a, c=c, s=s, rho=rho, L=Lp, U=Up)


def _miss_gradient(b, mq, mt, sq, st, walk, ref, lthr, lo, hi, p_miss, p):
    """``d (-log P(miss)) / d predictors`` ``[..., 5]`` (closed form, either backend), from :func:`_miss_parts`."""
    xp = b.xp
    a, c, sd, rho, Lp, Up = (p[k] for k in ("a", "c", "s", "rho", "L", "U"))
    zero = xp.zeros_like(a)
    inA = xp.abs(a) < CLIP                    # no threshold (a = -inf): a does not move with the predictors
    a = xp.clip(a, -CLIP, CLIP)
    da = [xp.where(inA, -1 / sq, 0.0), zero, xp.where(inA, -a, 0.0), zero, zero]
    dc = [-walk + zero, xp.ones_like(a), zero, zero, -(mq - ref) + zero]
    ds = [zero, zero, (walk * sq) ** 2 / sd, st ** 2 / sd, walk * sq ** 2 / sd]
    drho = [zero, zero, rho * (1 - (walk * sq / sd) ** 2), -rho * (st / sd) ** 2, -sq / sd - rho * walk * sq ** 2 / sd ** 2]
    inL = xp.abs((lo - c) / sd) < CLIP
    inU = xp.abs((hi - c) / sd) < CLIP
    phi_a = xp.exp(-0.5 * a * a - LOG_SQRT_2PI)
    h1, k1, r1 = _bvn_upper_grad(a, -Lp, -rho, b)
    h2, k2, r2 = _bvn_upper_grad(a, Up, rho, b)
    pm = xp.maximum(p_miss, xp.finfo(p_miss.dtype).tiny)
    out = []
    for j in range(5):
        dL = xp.where(inL, (-dc[j] - Lp * ds[j]) / sd, 0.0)
        dU = xp.where(inU, (-dc[j] - Up * ds[j]) / sd, 0.0)
        dp = phi_a * da[j] + h1 * da[j] - k1 * dL - r1 * drho[j] + h2 * da[j] + k2 * dU + r2 * drho[j]
        out.append(-dp / pm)
    return xp.stack(out, -1)


def censored_nll(pred, sel, seen, logq=None, t=None, *, grad=False):
    """Per-crossing NLL (module docstring). ``seen`` boolean; ``logq`` and ``t`` are read on seen crossings only
    (anything, NaN included, elsewhere). ``grad=True``: also ``d nll / d predictors``, ``[..., 5]`` (the closed
    form, NumPy or JAX)."""
    logq = np.nan if logq is None else logq
    t = np.nan if t is None else t
    b, (mq, mt, lsq, lst, walk, ref), (lthr, lo, hi), s, lq, tm = _prepare(pred, sel, seen, logq, t)
    xp = b.xp
    sq, st = xp.exp(lsq), xp.exp(lst)
    # seen: joint density (safe values on silent rows)
    lq_s = xp.where(s, lq, mq)
    tm_s = xp.where(s, tm, mt)
    z = (lq_s - mq) / sq
    r = (tm_s - mt + walk * (lq_s - ref)) / st
    seen_term = 0.5 * (z * z + r * r) + lsq + lst + 2 * LOG_SQRT_2PI
    # silent: probability of a miss (a floor keeps the log finite where it rounds to zero)
    p_miss, p = _miss_parts(b, mq, mt, sq, st, walk, ref, lthr, lo, hi)
    nll = xp.where(s, seen_term, -xp.log(xp.maximum(p_miss, xp.finfo(p_miss.dtype).tiny)))
    if not grad:
        return nll
    # seen: the joint density's gradient; silent: -d log P(miss) (derivatives of the pieces in the predictors)
    gs = xp.stack([-z / sq, -r / st, 1 - z * z, 1 - r * r, r * (lq_s - ref) / st], -1)
    gm = _miss_gradient(b, mq, mt, sq, st, walk, ref, lthr, lo, hi, p_miss, p)
    return nll, xp.where(s[..., None], gs, gm)


def p_selected(pred, sel):
    """Probability that a crossing gives a selected pulse, ``1 - P(miss)`` (either backend)."""
    b = backend(*pred, *sel)
    xp = b.xp
    _, (mq, mt, lsq, lst, walk, ref), (lthr, lo, hi), _, _, _ = _prepare(pred, sel, False, np.nan, np.nan)
    p_miss, _ = _miss_parts(b, mq, mt, xp.exp(lsq), xp.exp(lst), walk, ref, lthr, lo, hi)
    return 1 - p_miss


INFO_PARAMETERS = PREDICTORS + ("log_threshold",)
_INFO_GL = {}


def _ndtr_diff(b, lo, hi):
    """Phi(hi) - Phi(lo) (lo <= hi), from the upper tail where lo > 0: Phi rounds to 1 there (above ~5.4 in float32,
    ~8.3 in float64), which would lose the whole difference."""
    xp = b.xp
    return xp.where(lo > 0, b.ndtr(-lo) - b.ndtr(-hi), b.ndtr(hi) - b.ndtr(lo))


def _matmul(b, x, y):
    """x @ y; on JAX at the highest precision (a float32 dot on Ampere and newer GPUs may otherwise run in TF32, ~5e-4
    relative, as the other fit matmuls guard against: ``hepsimlib.fit``)."""
    if not b.jax:
        return x @ y
    import jax
    return b.xp.matmul(x, y, precision=jax.lax.Precision.HIGHEST)


def _std_moments(lo, hi, b=None):
    """``M_j = int_lo^hi phi(w) w^j dw``, j = 0..4, for a standard normal (NumPy or JAX, ``b`` the backend; infinite
    bounds allowed)."""
    b = backend(lo, hi) if b is None else b
    xp = b.xp
    lo, hi = xp.clip(lo, -CLIP, CLIP), xp.clip(hi, -CLIP, CLIP)
    pl, ph = xp.exp(-0.5 * lo * lo - LOG_SQRT_2PI), xp.exp(-0.5 * hi * hi - LOG_SQRT_2PI)
    m0 = _ndtr_diff(b, lo, hi)
    m1 = pl - ph
    m2 = m0 + lo * pl - hi * ph
    m3 = 2 * m1 + lo ** 2 * pl - hi ** 2 * ph
    m4 = 3 * m2 + lo ** 3 * pl - hi ** 3 * ph
    return m0, m1, m2, m3, m4


def censored_information(pred, sel, *, nodes=64, return_p_seen=False):
    """Expected (Fisher) information of the censored crossing likelihood, per crossing, in
    ``INFO_PARAMETERS`` = (mu_logq, mu_t, log_sigma_q, log_sigma_t, walk, log_threshold): ``[..., 6, 6]``.

    It is ``E[s s^T]`` with ``s`` the score of the observed outcome under the model: a selected pulse contributes
    ``int_seen f s s^T`` over the selected region, a miss ``P(miss) (d log P(miss)) (d log P(miss))^T``. With
    ``u = (log q - mu_logq) / sigma_q`` and ``w = (t - mu_t + walk (log q - logq_ref)) / sigma_t`` (independent
    standard normals) the seen score is a polynomial ``A(u) + B(u) w + C(u) w^2``, so the integral over the time window
    at fixed ``u`` is exact (moments of the standard normal); the integral over ``u >= a`` is a ``nodes``-point
    Gauss-Legendre rule on ``[max(a, -12), 12]``.

    The threshold moves the edge of the selected region, so the likelihood is not regular in it (a pulse just above a
    hard cut pins the cut at rate 1/n). Its information here is that of the detection outcome alone: the threshold
    changes ``P(miss)`` and not the shape of the selected density, so its score is ``D / P(miss)`` on a miss and
    ``-D / P(seen)`` on a selected pulse, ``D = d P(miss) / d log_threshold``. This is the regular, conservative
    measure (for a threshold that acts on a pulse amplitude smeared against the measured charge it is the whole of
    it), and it keeps ``E[score] = 0``.

    Summed over crossings and chained to a fit's parameters (``J^T I J``), this is the Asimov Fisher matrix of the
    censored fit. ``return_p_seen``: also return the selection probability ``[...]``. NumPy inputs: float64 NumPy
    out; JAX inputs: the input dtype, jit-safe (``nodes`` static)."""
    b, (mq, mt, lsq, lst, walk, ref), (lthr, lo, hi), _, _, _ = _prepare(pred, sel, False, np.nan, np.nan)
    xp = b.xp
    shape = mq.shape
    mq, mt, lsq, lst, walk, ref, lthr, lo, hi = (xp.ravel(v) for v in (mq, mt, lsq, lst, walk, ref, lthr, lo, hi))
    dt = mq.dtype
    sq, st = xp.exp(lsq), xp.exp(lst)
    n = mq.size
    a = (lthr - mq) / sq
    if nodes not in _INFO_GL:
        _INFO_GL[nodes] = np.polynomial.legendre.leggauss(nodes)
    x, wgl = (xp.asarray(v, dt) for v in _INFO_GL[nodes])
    u_lo = xp.clip(a, -12.0, 12.0)
    half = 0.5 * (12.0 - u_lo)
    u = u_lo[:, None] + half[:, None] * (x[None, :] + 1.0)                       # [n, K]
    wu = half[:, None] * wgl[None, :] * xp.exp(-0.5 * u * u - LOG_SQRT_2PI)     # quadrature weight x phi(u)
    c = mq - ref
    wl = (lo[:, None] - mt[:, None] + walk[:, None] * (c[:, None] + sq[:, None] * u)) / st[:, None]
    wh = (hi[:, None] - mt[:, None] + walk[:, None] * (c[:, None] + sq[:, None] * u)) / st[:, None]
    M = _std_moments(wl, wh, b)
    P = len(INFO_PARAMETERS)
    K = u.shape[1]
    # the score's coefficients of w^0, w^1, w^2 (A, B, C) in the parameters: [n, K, 3, P]
    zero = xp.zeros_like(u)
    one = xp.ones_like(u)
    Z = xp.stack([xp.stack([u / sq[:, None], zero, u * u - 1.0, -one, zero, zero], -1),
                  xp.stack([zero, one / st[:, None], zero, zero, -(c[:, None] + sq[:, None] * u) / st[:, None], zero],
                           -1),
                  xp.stack([zero, zero, zero, one, zero, zero], -1)], -2)
    # E_w[s s^T] at a node = sum_ab Z_a M_(a+b) Z_b^T; summed over the nodes with their weights as one batched matmul
    # (a [n, P, 3K] x [n, 3K, P] product), not nine 3-operand einsums (unoptimised, ~60 % of a marginal fit's time)
    # (the node weight folded into the [n, K, 3, 3] moments, so no weighted copy of Z is held)
    Mab = xp.stack([xp.stack([wu * M[i + j] for j in range(3)], -1) for i in range(3)], -2)   # [n, K, 3, 3]
    Y = _matmul(b, Mab, Z)                                                                    # [n, K, 3, P]
    info = _matmul(b, xp.swapaxes(Z.reshape(n, 3 * K, P), 1, 2), Y.reshape(n, 3 * K, P))
    # silent: P(miss) (d log P(miss))^2 in the predictors; -d log P(miss) is censored_nll's analytic miss gradient
    p_raw, parts = _miss_parts(b, mq, mt, sq, st, walk, ref, lthr, lo, hi)
    tiny = xp.finfo(dt).tiny
    p_miss = xp.maximum(p_raw, tiny)               # exp of censored_nll's floored -log P(miss)
    g = _miss_gradient(b, mq, mt, sq, st, walk, ref, lthr, lo, hi, p_raw, parts)
    p_seen = 1.0 - p_miss
    s_miss = xp.where(xp.isfinite(g), -g, 0.0)
    # threshold: information of the detection outcome only (Bernoulli in D = d P(miss) / d log_threshold); see the
    # docstring for why the support edge is left out
    ac = xp.clip(a, -CLIP, CLIP)                                                  # no threshold: a = -inf
    pa = xp.exp(-0.5 * ac ** 2 - LOG_SQRT_2PI)
    wl_a = (lo - mt + walk * (c + sq * ac)) / st
    wh_a = (hi - mt + walk * (c + sq * ac)) / st
    D = pa * _ndtr_diff(b, xp.clip(wl_a, -CLIP, CLIP), xp.clip(wh_a, -CLIP, CLIP)) / sq
    D = xp.where(xp.isfinite(D), D, 0.0)
    ok = (p_miss > tiny) & (p_seen > tiny)
    col = xp.where(ok[:, None], D[:, None] * s_miss / xp.maximum(p_seen, tiny)[:, None], 0.0)          # [n, 5]
    d55 = xp.where(ok, D * D / xp.maximum(p_miss * p_seen, tiny), 0.0)
    # the selected part has no log_threshold row or column (Z's last column is zero): add the miss block and the
    # threshold border
    miss = p_miss[:, None, None] * s_miss[:, :, None] * s_miss[:, None, :]
    top = xp.concatenate([miss, col[:, :, None]], -1)                                                  # [n, 5, 6]
    bottom = xp.concatenate([col[:, None, :], d55[:, None, None]], -1)                                 # [n, 1, 6]
    info = info + xp.concatenate([top, bottom], 1)
    info = 0.5 * (info + xp.swapaxes(info, 1, 2))
    info = info.reshape(shape + (P, P))
    if return_p_seen:
        return info, (1.0 - p_miss).reshape(shape)
    return info


def censored_charge_nll(mu_logq, log_sigma_q, log_threshold, seen, logq=None, *, p_bkg=0.0, bkg_mu_logq=0.0,
                        bkg_log_sigma_q=0.0, threshold_width=0.0):
    """Per-channel NLL of a charge-only seen/silent observation with an in-gate background admixture.

    The charge part of :func:`censored_nll` without the time (a selection that gates the time but does not fit it):
    the signal's log charge is ``Normal(mu_logq, sigma_q)`` and a pulse of log charge ``x`` is seen with probability
    ``T(x) = Phi((x - log_threshold) / w)``, ``w = threshold_width`` (``w = 0``: the hard cut ``x >= log_threshold``,
    where the seen density is used as given, i.e. the data are assumed to hold no seen charge below the threshold). A
    background pulse (noise, an accidental hit) that passes the threshold falls into the gate with probability ``p_bkg``
    (0 <= p_bkg < 1; the probability of a passing pulse, not the raw in-gate rate) and is seen in place of a missed
    signal, its log charge ``Normal(bkg_mu_logq, bkg_sigma_q)`` restricted to passing pulses::

        seen:   L = T(log q) [N(log q; mu, sigma_q) + Phi(a) p_bkg N(log q; mu_b, sigma_b) / Phi(-a_b)]
        silent: L = Phi(a) (1 - p_bkg)
        a = (log_threshold - mu) / sqrt(sigma_q^2 + w^2),  a_b = (log_threshold - mu_b) / sqrt(sigma_b^2 + w^2)

    (a signal and a background pulse together count as the signal). With a floated threshold use ``w > 0``: under the
    hard cut the NLL falls monotonically as the threshold rises towards the smallest seen charge (the information is
    only in the missing indicator), so the threshold has no interior optimum. With ``p_bkg = 0`` it is the censored
    log-normal charge likelihood: a seen channel the signal cannot reach (``mu`` far below the threshold) then costs its
    whole Gaussian tail, which is what the background term is for. NumPy or JAX (the input dtype, differentiable, also
    in ``p_bkg`` at 0 except on seen channels the background dominates), every argument broadcast; ``logq`` is read on
    seen channels only."""
    logq = np.nan if logq is None else logq
    b = backend(mu_logq, log_sigma_q, log_threshold, logq, p_bkg, bkg_mu_logq, bkg_log_sigma_q, threshold_width)
    xp = b.xp
    mq, lsq, lthr, lq, pb, mb, lsb, w = floating(b, mu_logq, log_sigma_q, log_threshold, logq, p_bkg, bkg_mu_logq,
                                                 bkg_log_sigma_q, threshold_width)
    s = xp.asarray(seen, bool)
    lq_s = xp.where(s, lq, mq)
    w2 = w * w
    z = (lq_s - mq) / xp.exp(lsq)
    log_sig = -0.5 * z * z - lsq - LOG_SQRT_2PI
    a = xp.clip((lthr - mq) / xp.sqrt(xp.exp(2 * lsq) + w2), -CLIP, CLIP)
    log_miss = b.log_ndtr(a)
    zb = (lq_s - mb) / xp.exp(lsb)
    ab = xp.clip((lthr - mb) / xp.sqrt(xp.exp(2 * lsb) + w2), -CLIP, CLIP)
    soft = w > 0
    log_turn_on = xp.where(soft, b.log_ndtr(xp.clip((lq_s - lthr) / xp.where(soft, w, 1.0), -CLIP, CLIP)), 0.0)
    # d = log of X / N_sig, X = Phi(a) N(log q; mu_b, sigma_b) / Phi(-a_b) the background density without p_bkg:
    # seen NLL = -log T - log N_sig - log(1 + p_bkg e^d), smooth in p_bkg at 0 where d <= 0 (d/dp_bkg = -e^d there;
    # +1 on silent channels). Where d > 0 it is written d + log(p_bkg + e^-d), which at p_bkg = 0 is the signal alone.
    d = log_miss - 0.5 * zb * zb - lsb - LOG_SQRT_2PI - b.log_ndtr(-ab) - log_sig
    small = d <= 0
    term_a = xp.log1p(pb * xp.exp(xp.where(small, d, 0.0)))
    d_b = xp.where(small, 1.0, d)
    has_b = pb > 0
    term_b = xp.where(has_b, d_b + xp.log(xp.where(has_b, pb, 1.0) + xp.exp(-d_b)), 0.0)
    seen_term = -(log_turn_on + log_sig + xp.where(small, term_a, term_b))
    silent_term = -(log_miss + xp.log1p(-pb))
    return xp.where(s, seen_term, silent_term)
