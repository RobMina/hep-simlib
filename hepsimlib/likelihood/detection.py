"""Detection as a probability (docs/calibration.md, 2.3).

A fit that stops before digitization does not differentiate a pulse finder or a discriminator. It models
detection as the probability that the number of photoelectrons ``N ~ Poisson(mu)`` reaches an integer threshold
``n``, a smooth function of the expected count ``mu``:

    P(N >= n) = 1 - Q(n, mu),   Q(n, mu) = P(N < n) = sum_{k < n} exp(-mu) mu^k / k!
    d P / d mu = Pois(n - 1; mu)

Both logarithms are computed without cancellation: ``log Q`` as an exact finite log-sum-exp, and ``log P`` from the
Poisson tail series where ``mu`` is small next to ``n`` (where ``1 - Q`` loses digits), else as
``log(-expm1(log Q))``. NumPy (float64, with the analytic derivatives :func:`d_log_p_detect`,
:func:`d_log_p_miss`) or JAX (input dtype, with the same analytic derivative as a custom JVP). Thresholds are
integers >= 1, given as NumPy values (they fix the loop sizes); they broadcast against ``mu``.
"""
from typing import NamedTuple

import numpy as np

from ._special import backend, floating

TAIL_TERMS = 100       # terms of the tail series, used where mu / (n + 1) < TAIL_RATIO
TAIL_RATIO = 0.7       # 0.7**100 ~ 3e-16


def _threshold(threshold):
    n = np.asarray(threshold)
    if n.dtype.kind == "f":
        if not np.all(n == np.round(n)):
            raise ValueError("thresholds are integer photoelectron counts")
        n = n.astype(np.int64)
    if n.dtype.kind not in "iu" or np.any(n < 1):
        raise ValueError("thresholds must be integers >= 1 (NumPy values, not traced)")
    return n


def _xlogy(b, k, mu):
    """k log mu with 0 log 0 = 0 and k log 0 = -inf for k > 0."""
    xp = b.xp
    pos = mu > 0
    lm = xp.log(xp.where(pos, mu, 1.0))
    return xp.where(pos, k * lm, xp.where(k == 0, 0.0, -xp.inf))


def _log_pois(b, k, mu):
    """log Pois(k; mu), k >= 0 (array, broadcast with mu)."""
    return -mu + _xlogy(b, k, mu) - b.gammaln(k + 1.0)


def _logs(b, mu, n):
    """(log P(N >= n), log P(N < n)): the tail series where mu is small next to n, the exact finite log-sum-exp
    elsewhere; each one computed from the side where it has no cancellation."""
    xp = b.xp
    nf = xp.asarray(n, mu.dtype)
    K = int(np.max(n))
    k = xp.arange(K, dtype=mu.dtype)
    terms = xp.where(k < nf[..., None], _log_pois(b, k, mu[..., None]), -xp.inf)
    lse = xp.minimum(b.logsumexp(terms, axis=-1), 0.0)
    j = xp.arange(TAIL_TERMS, dtype=mu.dtype)
    lmu = xp.log(xp.where(mu > 0, mu, 1.0))[..., None]
    series = b.logsumexp(j * lmu - (b.gammaln(nf[..., None] + j + 1) - b.gammaln(nf[..., None] + 1)), axis=-1)
    tail = xp.minimum(_log_pois(b, nf, mu) + series, 0.0)
    small = mu < TAIL_RATIO * (nf + 1)
    tiny = xp.finfo(mu.dtype).tiny
    log_p = xp.where(small, tail, xp.log(xp.maximum(-xp.expm1(xp.minimum(lse, -tiny)), tiny)))
    tail_safe = xp.where(small, xp.minimum(tail, -tiny), -1.0)      # no log(0) in the unused branch
    log_q = xp.where(small, xp.log1p(-xp.exp(tail_safe)), lse)
    return log_p, log_q


def _log_p(b, mu, n):
    return _logs(b, mu, n)[0]


def _log_q(b, mu, n):
    return _logs(b, mu, n)[1]


def _prep(mu, threshold):
    b = backend(mu)
    (mu,) = floating(b, mu)
    n = np.broadcast_to(_threshold(threshold), np.broadcast_shapes(np.shape(threshold), tuple(mu.shape)))
    mu = b.xp.broadcast_to(mu, n.shape)
    if not b.jax and np.any(mu < 0):
        raise ValueError("expected counts must be non-negative")
    return b, mu, n


def log_p_detect(mu, threshold):
    """log P(N >= threshold) for N ~ Poisson(mu)."""
    b, mu, n = _prep(mu, threshold)
    if not b.jax:
        return _log_p(b, mu, n)
    import jax

    @jax.custom_jvp
    def f(m):
        return _log_p(b, m, n)

    @f.defjvp
    def _(primals, tangents):
        (m,), (dm,) = primals, tangents
        lp = f(m)
        return lp, dm * b.xp.exp(_log_pois(b, b.xp.asarray(n - 1, m.dtype), m) - lp)

    return f(mu)


def log_p_miss(mu, threshold):
    """log P(N < threshold) for N ~ Poisson(mu)."""
    b, mu, n = _prep(mu, threshold)
    if not b.jax:
        return _log_q(b, mu, n)
    import jax

    @jax.custom_jvp
    def f(m):
        return _log_q(b, m, n)

    @f.defjvp
    def _(primals, tangents):
        (m,), (dm,) = primals, tangents
        lq = f(m)
        return lq, -dm * b.xp.exp(_log_pois(b, b.xp.asarray(n - 1, m.dtype), m) - lq)

    return f(mu)


def p_detect(mu, threshold):
    b = backend(mu)
    return b.xp.exp(log_p_detect(mu, threshold))


def d_log_p_detect(mu, threshold):
    """d log P(N >= n) / d mu = Pois(n - 1; mu) / P(N >= n) (NumPy, float64)."""
    b, mu, n = _prep(np.asarray(mu, np.float64), threshold)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return np.exp(_log_pois(b, (n - 1).astype(np.float64), mu) - _log_p(b, mu, n))


def d_log_p_miss(mu, threshold):
    """d log P(N < n) / d mu = -Pois(n - 1; mu) / P(N < n) (NumPy, float64)."""
    b, mu, n = _prep(np.asarray(mu, np.float64), threshold)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return -np.exp(_log_pois(b, (n - 1).astype(np.float64), mu) - _log_q(b, mu, n))


def detection_nll(mu, threshold, seen, *, grad=False):
    """Per-row Bernoulli NLL of seen (1) / silent (0) with ``p = P(N >= threshold)``; ``seen`` may be a fraction
    (expected, Asimov data). ``grad=True`` (NumPy) also returns ``d nll / d mu``."""
    lp, lq = log_p_detect(mu, threshold), log_p_miss(mu, threshold)
    b = backend(lp)
    s = b.xp.asarray(seen, lp.dtype)
    xp = b.xp
    nll = -(xp.where(s > 0, s * lp, 0.0) + xp.where(s < 1, (1 - s) * lq, 0.0))
    if not grad:
        return nll
    if b.jax:
        raise ValueError("grad=True is the NumPy analytic derivative; use jax.grad with JAX inputs")
    with np.errstate(invalid="ignore"):
        g = -(np.where(s > 0, s * d_log_p_detect(mu, threshold), 0.0)
              + np.where(s < 1, (1 - s) * d_log_p_miss(mu, threshold), 0.0))
    return nll, g


# ------------------------------------------------------------------------------------------------------------------
# Continuous effective threshold, pulse-efficiency turn-on, dark-pulse tail and the background remainder
# ------------------------------------------------------------------------------------------------------------------
#
# A fitted threshold is a continuous parameter. The continuous extension of the Poisson tail used here is the
# regularized lower incomplete gamma function,
#
#     P(N >= a) := P(a, mu) = gamma(a, mu) / Gamma(a),      P(N < a) := Q(a, mu) = 1 - P(a, mu),
#
# exact at integer ``a`` (the integer functions above) and smooth in ``a`` between. Its generative model is the arrival
# time of the a-th photoelectron of a unit-rate process: the pulse is seen when ``Gamma(a, 1) <= mu``. Both logs are
# computed without cancellation: P from its power series where ``mu < a + 1`` and Q from its continued fraction
# (modified Lentz) elsewhere, each with its exact derivatives in ``mu`` and in ``a`` carried through the same loop
# (dual numbers), so the JAX version has an exact custom JVP in both arguments and the NumPy version returns the
# analytic gradient. Thresholds lie in [MIN_THRESHOLD, MAX_THRESHOLD]: the loops have a fixed number of terms, enough
# for 1e-15 relative accuracy over that range.

SERIES_TERMS = 256
CF_TERMS = 256
MIN_THRESHOLD = 0.5        # photoelectrons: below this the effective threshold has no physical meaning
MAX_THRESHOLD = 300.0      # sqrt(78 (a + 1)) < SERIES_TERMS: series and continued fraction converge to 1e-17
FPMIN = 1e-30
GL_NODES = 32              # Gauss-Legendre nodes of the threshold jitter inside the limits (turn-on width)
JITTER_SPAN = 8.0          # the jitter integral covers a0 +- 8 w (the Gaussian mass beyond is 1.2e-15 per side)
BOREL_TAIL_TERMS = 200     # terms of the Borel tail beyond the largest threshold ((lam e^(1-lam))^200 < 1e-17)
BOREL_MAX_LAM = 0.5        # ... for lam <= 0.5 (SiPM cross-talk is a few %)


def _fori(b, n, body, init):
    """``for i in 1..n: carry = body(i, carry)``: a Python loop for NumPy, ``lax.fori_loop`` for JAX."""
    if b.jax:
        import jax
        return jax.lax.fori_loop(1, n + 1, body, init)
    v = init
    for i in range(1, n + 1):
        v = body(i, v)
    return v


def _digamma(b, x):
    if b.jax:
        import jax.scipy.special as jsp
        return jsp.digamma(x)
    import scipy.special as sp
    return sp.digamma(x)


def _cont_core(b, mu, a):
    """(log P, log Q, d log P / d mu, d log P / d a, d log Q / d mu, d log Q / d a) of the regularized incomplete
    gamma pair at expected count ``mu >= 0`` and continuous threshold ``a`` (same shape, same dtype)."""
    if b.jax:
        return _cont_core_impl(b, mu, a)
    with np.errstate(all="ignore"):      # overflow in the branch a where does not select
        return _cont_core_impl(b, mu, a)


def _cont_core_impl(b, mu, a):
    xp = b.xp
    dt = mu.dtype
    tiny = xp.finfo(dt).tiny
    pos = mu > 0
    mu_s = xp.where(pos, mu, 1.0)
    lmu = xp.log(mu_s)
    series = mu < a + 1
    # --- power series of P: P = x^a e^-x / Gamma(a + 1) * S, S = sum_j prod_{i <= j} x / (a + i); dS / da alongside
    xs = xp.where(series & pos, mu_s, 0.5 * (a + 1))

    def sbody(i, c):
        term, dterm, s, ds = c
        ai = a + xp.asarray(i, dt)
        r = xs / ai
        dterm = r * (dterm - term / ai)
        term = term * r
        return term, dterm, s + term, ds + dterm

    one, zero = xp.ones_like(mu), xp.zeros_like(mu)
    _, _, s, ds = _fori(b, SERIES_TERMS, sbody, (one, zero, one, zero))
    lp_s = xp.minimum(a * lmu - mu - b.gammaln(a + 1) + xp.log(s), 0.0)
    dlp_da_s = lmu - _digamma(b, a + 1) + ds / s
    # --- continued fraction of Q: Q = x^a e^-x / Gamma(a) * h (modified Lentz), dh / da alongside
    xc = xp.where(series | ~pos, a + 2.0, mu_s)
    fpmin = xp.asarray(FPMIN, dt)
    b0 = xc + 1 - a
    d0 = 1 / b0
    init = (b0, -one, one / fpmin, zero, d0, d0 * d0, d0, d0 * d0)   # bb, dbb, c, dc, d, dd, h, dh

    def cbody(i, cr):
        bb, dbb, c, dc, d, dd, h, dh = cr
        fi = xp.asarray(i, dt)
        an = -fi * (fi - a)
        dan = fi
        bb = bb + 2
        D = an * d + bb
        dD = dan * d + an * dd + dbb
        clampD = xp.abs(D) < fpmin
        D, dD = xp.where(clampD, fpmin, D), xp.where(clampD, 0.0, dD)
        C = bb + an / c
        dC = dbb + (dan * c - an * dc) / (c * c)
        clampC = xp.abs(C) < fpmin
        C, dC = xp.where(clampC, fpmin, C), xp.where(clampC, 0.0, dC)
        d, dd = 1 / D, -dD / (D * D)
        dh = dh * d * C + h * (dd * C + d * dC)
        h = h * d * C
        return bb, dbb, C, dC, d, dd, h, dh

    *_, h, dh = _fori(b, CF_TERMS, cbody, init)
    hpos = h > 0
    h_s = xp.where(hpos, h, 1.0)
    lq_c = xp.minimum(a * lmu - mu - b.gammaln(a) + xp.log(h_s), 0.0)
    dlq_da_c = lmu - _digamma(b, a) + dh / h_s
    # --- each log from the side without cancellation
    lp = xp.where(series, lp_s, xp.log(xp.maximum(-xp.expm1(xp.minimum(lq_c, -tiny)), tiny)))
    lq = xp.where(series, xp.log(xp.maximum(-xp.expm1(xp.minimum(lp_s, -tiny)), tiny)), lq_c)
    lp = xp.where(pos, lp, -xp.inf)
    lq = xp.where(pos, lq, 0.0)
    lpois = -mu_s + (a - 1) * lmu - b.gammaln(a)              # log of d P / d mu = mu^(a-1) e^-mu / Gamma(a)
    lp_f = xp.where(pos, lp, 0.0)
    dlp_dmu = xp.where(pos, xp.exp(lpois - lp_f), 0.0)
    dlq_dmu = xp.where(pos, -xp.exp(lpois - lq), 0.0)
    # Q / P < 1 where the continued fraction is used (the median of Gamma(a) is below a + 1) and P / Q < 12 where
    # the series is used (a >= 0.5); the clip only keeps the unselected branch finite
    dlp_da = xp.where(series, dlp_da_s, -xp.exp(xp.minimum(lq - lp_f, 50.0)) * dlq_da_c)
    dlq_da = xp.where(series, -xp.exp(xp.minimum(lp_f - lq, 50.0)) * dlp_da_s, dlq_da_c)
    dlp_da = xp.where(pos, dlp_da, 0.0)
    dlq_da = xp.where(pos, dlq_da, 0.0)
    return lp, lq, dlp_dmu, dlp_da, dlq_dmu, dlq_da


def _prep_cont(mu, threshold):
    b = backend(mu, threshold)
    mu, a = floating(b, mu, threshold)
    shape = np.broadcast_shapes(tuple(mu.shape), tuple(a.shape))
    mu, a = b.xp.broadcast_to(mu, shape), b.xp.broadcast_to(a, shape)
    if not b.jax:
        if np.any(mu < 0) or not np.all(np.isfinite(mu)):
            raise ValueError("expected counts must be finite and non-negative")
        if np.any(a < MIN_THRESHOLD) or np.any(a > MAX_THRESHOLD) or not np.all(np.isfinite(a)):
            raise ValueError(f"continuous thresholds must lie in [{MIN_THRESHOLD}, {MAX_THRESHOLD}] photoelectrons")
    return b, mu, a


def _cont_logs(b, mu, a):
    """(log P, log Q); under JAX with an exact custom JVP in both arguments."""
    if not b.jax:
        return _cont_core(b, mu, a)[:2]
    import jax

    @jax.custom_jvp
    def f(m, t):
        return _cont_core(b, m, t)[:2]

    @f.defjvp
    def _(primals, tangents):
        (m, t), (dm, dtt) = primals, tangents
        lp, lq, pm, pa, qm, qa = _cont_core(b, m, t)
        return (lp, lq), (pm * dm + pa * dtt, qm * dm + qa * dtt)

    return f(mu, a)


def log_p_detect_continuous(mu, threshold):
    """log P(N >= threshold) with a continuous threshold (photoelectrons): ``log P(threshold, mu)``, the regularized
    lower incomplete gamma function; equal to :func:`log_p_detect` at integer thresholds. JAX inputs are not
    range-checked (they may be traced): a threshold outside [MIN_THRESHOLD, MAX_THRESHOLD] gives NaN or a wrong
    value."""
    b, mu, a = _prep_cont(mu, threshold)
    return _cont_logs(b, mu, a)[0]


def log_p_miss_continuous(mu, threshold):
    """log P(N < threshold) with a continuous threshold: ``log Q(threshold, mu)``."""
    b, mu, a = _prep_cont(mu, threshold)
    return _cont_logs(b, mu, a)[1]


def d_log_p_continuous(mu, threshold):
    """Analytic derivatives (NumPy, float64): ``(d log P / d mu, d log P / d threshold, d log Q / d mu,
    d log Q / d threshold)``."""
    b, mu, a = _prep_cont(np.asarray(mu, np.float64), np.asarray(threshold, np.float64))
    if b.jax:
        raise ValueError("d_log_p_continuous is the NumPy derivative; use jax.grad with JAX inputs")
    return _cont_core(b, mu, a)[2:]


# --- pulse-efficiency turn-on ---------------------------------------------------------------------------------------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(GL_NODES)


def _log1mexp(xp, x):
    """log(1 - exp(x)) for x <= 0 (-inf at x = 0)."""
    return xp.log(-xp.expm1(xp.minimum(x, 0.0)))


def _jitter_parts(b, mu, a0, w):
    """E over a ~ Normal(a0, w), held in [MIN_THRESHOLD, MAX_THRESHOLD], of P(a, mu) and Q(a, mu): logs and the
    derivatives of the logs in (mu, a0, w).

    The mass outside the limits is exact (``Phi`` times P at the limit), the inside is a ``GL_NODES``-point
    Gauss-Legendre rule on ``[L, U] = [max(MIN, a0 - 8 w), min(MAX, a0 + 8 w)]``: the integrand is smooth there (the
    clip is at the ends, not inside). The derivatives in (a0, w) differentiate the Gaussian density under the integral
    (Leibniz rule, with the moving ends), so they need no derivative of P in a."""
    xp = b.xp
    dt = mu.dtype
    lo, hi = MIN_THRESHOLD, MAX_THRESHOLD
    span = JITTER_SPAN
    log_s2pi = float(0.5 * np.log(2 * np.pi))
    L_free, U_free = a0 - span * w, a0 + span * w
    L = xp.maximum(L_free, lo)
    U = xp.minimum(U_free, hi)
    half = 0.5 * (U - L)
    x = xp.asarray(_GL_X, dt)
    node = L[..., None] + half[..., None] * (x + 1)
    zg = (node - a0[..., None]) / w[..., None]
    lw_g = (xp.asarray(np.log(_GL_W), dt) + xp.log(half)[..., None] - 0.5 * zg * zg - log_s2pi
            - xp.log(w)[..., None])
    z_lo, z_hi = (lo - a0) / w, (hi - a0) / w
    lw_lo, lw_hi = b.log_ndtr(z_lo), b.log_ndtr(-z_hi)
    ninf = xp.full_like(L, -xp.inf)
    nodes = xp.concatenate([node, xp.stack([xp.full_like(L, lo), xp.full_like(L, hi), L, U], -1)], -1)
    lw = xp.concatenate([lw_g, xp.stack([lw_lo, lw_hi, ninf, ninf], -1)], -1)
    G = node.shape[-1]
    lX = _cont_core(b, xp.broadcast_to(mu[..., None], nodes.shape), nodes)
    # d log(weight) / d a0 and d w for the value nodes (Gaussian density inside; Phi ratios outside)
    r_lo = xp.exp(-0.5 * z_lo * z_lo - log_s2pi - lw_lo)        # phi / Phi at z_lo
    r_hi = xp.exp(-0.5 * z_hi * z_hi - log_s2pi - lw_hi)        # phi(z_hi) / Phi(-z_hi)
    ha = xp.concatenate([zg / w[..., None], xp.stack([-r_lo / w, r_hi / w], -1)], -1)
    hw = xp.concatenate([(zg * zg - 1) / w[..., None], xp.stack([-r_lo * z_lo / w, r_hi * z_hi / w], -1)], -1)
    # the moving ends: +f(U) U' - f(L) L', f = P(a) phi(z) / w
    dU = (U_free < hi), (U_free < hi)
    dL = (L_free > lo), (L_free > lo)
    zU, zL = (U - a0) / w, (L - a0) / w
    out = []
    for lv, dmu in ((lX[0], lX[2]), (lX[1], lX[4])):
        tot = b.logsumexp(lw + lv, axis=-1)
        fin = xp.isfinite(tot)
        tot_s = xp.where(fin, tot, 0.0)
        wt = xp.where(fin[..., None], xp.exp(lw + lv - tot_s[..., None]), 0.0)
        wv = wt[..., :G + 2]
        d_mu = xp.sum(wt * dmu, -1)
        fU = xp.where(fin, xp.exp(xp.minimum(lv[..., G + 3] - 0.5 * zU * zU - log_s2pi - xp.log(w) - tot_s, 50.0)), 0.0)
        fL = xp.where(fin, xp.exp(xp.minimum(lv[..., G + 2] - 0.5 * zL * zL - log_s2pi - xp.log(w) - tot_s, 50.0)), 0.0)
        d_a = xp.sum(wv * ha, -1) + xp.where(dU[0], fU, 0.0) - xp.where(dL[0], fL, 0.0)
        d_w = xp.sum(wv * hw, -1) + xp.where(dU[1], span * fU, 0.0) + xp.where(dL[1], span * fL, 0.0)
        out.append((tot, d_mu, d_a, d_w))
    return out


def _turn_on_parts(b, mu, a, width, log_ineff):
    """Per row (log p_seen, log p_miss) and their derivatives in (mu, threshold, width, log_inefficiency)."""
    xp = b.xp
    if width is None:
        lp, lq, pm, pa, qm, qa = _cont_core(b, mu, a)
        dpw = dqw = xp.zeros_like(mu)
    else:
        (lp, pm, pa, dpw), (lq, qm, qa, dqw) = _jitter_parts(b, mu, a, width)
    if log_ineff is None:
        z = xp.zeros_like(mu)
        return (lp, lq), (xp.stack([pm, pa, dpw, z], -1), xp.stack([qm, qa, dqw, z], -1))
    l1 = _log1mexp(xp, log_ineff)                       # log(1 - eps)
    dl1 = -xp.exp(log_ineff - l1)                       # d log(1 - eps) / d log eps
    seen = l1 + lp
    miss = xp.logaddexp(log_ineff, l1 + lq)
    r = xp.exp(l1 + lq - miss)                          # share of the miss from the threshold
    ds = xp.stack([pm, pa, dpw, xp.broadcast_to(dl1, mu.shape)], -1)
    dm = xp.stack([r * qm, r * qa, r * dqw, (1 - r) + r * dl1], -1)
    return (seen, miss), (ds, dm)


def _prep_turn_on(mu, threshold, width, log_inefficiency):
    extra = [x for x in (width, log_inefficiency) if x is not None]
    b = backend(mu, threshold, *extra)
    arrs = floating(b, mu, threshold, *extra)
    shape = np.broadcast_shapes(*(tuple(x.shape) for x in arrs))
    arrs = [b.xp.broadcast_to(x, shape) for x in arrs]
    mu, a = arrs[:2]
    rest = iter(arrs[2:])
    w = next(rest) if width is not None else None
    le = next(rest) if log_inefficiency is not None else None
    if not b.jax:
        _prep_cont(mu, a)
        if w is not None and (np.any(w <= 0) or not np.all(np.isfinite(w))):
            raise ValueError("the turn-on width must be finite and > 0 (use None for no jitter)")
        if le is not None and np.any(le >= 0):
            raise ValueError("log_inefficiency must be < 0 (use None for a full plateau)")
    return b, mu, a, w, le


def turn_on_logs(mu, threshold, *, width=None, log_inefficiency=None):
    """(log p_seen, log p_miss) of the pulse-efficiency turn-on in the expected photoelectron count ``mu``:

        p_seen = (1 - eps) E_{a ~ Normal(threshold, width)} [P(a, mu)],    p_miss = 1 - p_seen,

    the continuous-threshold detection probability averaged over a Gaussian threshold jitter ``width > 0``, the
    jittered threshold held in [MIN_THRESHOLD, MAX_THRESHOLD] (the mass beyond each limit exactly, the inside by
    ``GL_NODES``-point Gauss-Legendre over +- 8 widths: 1e-15 absolute; 1e-8 relative near the turn-on, down to
    ~1e-6 relative where the threshold is tens of PE above the light with a jitter of several PE), times a
    plateau ``1 - eps``,
    ``eps = exp(log_inefficiency)``. ``width=None`` (no jitter) and ``log_inefficiency=None`` (full plateau) skip
    those terms. NumPy or JAX; under JAX every argument is differentiable."""
    b, mu, a, w, le = _prep_turn_on(mu, threshold, width, log_inefficiency)
    if not b.jax:
        return _turn_on_parts(b, mu, a, w, le)[0]
    import jax
    has_w, has_e = w is not None, le is not None
    zero = b.xp.zeros_like(mu)

    def parts(m, t, ww, ee):
        return _turn_on_parts(b, m, t, ww if has_w else None, ee if has_e else None)

    @jax.custom_jvp
    def f(m, t, ww, ee):
        return parts(m, t, ww, ee)[0]

    @f.defjvp
    def _(primals, tangents):
        (seen, miss), (ds, dm) = parts(*primals)
        tans = tangents      # (d mu, d threshold, d width, d log_inefficiency); unused columns are zero
        return (seen, miss), (sum(ds[..., c] * x for c, x in enumerate(tans)),
                              sum(dm[..., c] * x for c, x in enumerate(tans)))

    return f(mu, a, w if has_w else zero, le if has_e else zero)


def turn_on_nll(mu, threshold, seen, *, width=None, log_inefficiency=None, grad=False):
    """Per-row Bernoulli NLL of seen (1) / silent (0) under :func:`turn_on_logs`; ``seen`` may be a fraction (Asimov
    data). ``grad=True`` (NumPy) also returns ``d nll / d (mu, threshold, width, log_inefficiency)``, ``[n, 4]``
    (zero columns for the terms left out)."""
    b, mu, a, w, le = _prep_turn_on(mu, threshold, width, log_inefficiency)
    xp = b.xp
    if b.jax:
        if grad:
            raise ValueError("grad=True is the NumPy analytic derivative; use jax.grad with JAX inputs")
        ls, lm = turn_on_logs(mu, a, width=w, log_inefficiency=le)
        s = xp.asarray(seen, ls.dtype)
        return -(xp.where(s > 0, s * ls, 0.0) + xp.where(s < 1, (1 - s) * lm, 0.0))
    (ls, lm), (ds, dm) = _turn_on_parts(b, mu, a, w, le)
    s = np.broadcast_to(np.asarray(seen, np.float64), ls.shape)
    ls_s, lm_s = np.where(s > 0, ls, 0.0), np.where(s < 1, lm, 0.0)       # no 0 * -inf
    nll = -(np.where(s > 0, s * ls_s, 0.0) + np.where(s < 1, (1 - s) * lm_s, 0.0))
    if not grad:
        return nll
    g = -(np.where(s > 0, s, 0.0)[..., None] * ds + np.where(s < 1, 1 - s, 0.0)[..., None] * dm)
    return nll, g


# --- dark pulses: Borel tail with a continuous threshold ------------------------------------------------------------
def log_p_borel_at_least(lam, threshold, *, kmax=None):
    """log P(N >= threshold) for the number of fired cells of one avalanche, N ~ Borel(lam) (cross-talk chain; the
    dark-pulse charge in photoelectrons), at a continuous threshold. Between integers the threshold is dithered,
    ``N + U >= threshold`` with ``U ~ Uniform(0, 1)``, so the survival is linear between the integer values
    ``S(k) = P(N >= k)``. ``kmax`` (static) bounds the integer thresholds; NumPy takes ``ceil(max threshold)``, JAX
    callers with a traced threshold must give it (thresholds above it are held at ``kmax``: not checked under JAX)."""
    from .spectra import borel_pmf
    b = backend(lam, threshold)
    lam, t = floating(b, lam, threshold)
    xp = b.xp
    shape = np.broadcast_shapes(tuple(lam.shape), tuple(t.shape))
    lam, t = xp.broadcast_to(lam, shape), xp.broadcast_to(t, shape)
    if kmax is None:
        if b.jax:
            raise ValueError("give kmax with JAX inputs")
        kmax = int(np.ceil(np.max(t))) if t.size else 1
    kmax = max(int(kmax), 1)
    if not b.jax and (np.any(lam < 0) or np.any(lam > BOREL_MAX_LAM) or np.any(t > kmax)):
        raise ValueError(f"need 0 <= lam <= {BOREL_MAX_LAM} and threshold <= kmax")
    n = xp.arange(1, kmax + BOREL_TAIL_TERMS + 1, dtype=lam.dtype)
    pmf = borel_pmf(n, lam[..., None])
    tail = xp.flip(xp.cumsum(xp.flip(pmf, -1), -1), -1)        # S(k) = sum_{n >= k}, summed from the small end
    S = xp.concatenate([xp.ones_like(tail[..., :1]), tail[..., 1:kmax + 1]], -1)   # S(1) = 1 exactly; k = 1..kmax+1
    tc = xp.clip(t, 1.0, float(kmax))
    k0 = xp.floor(tc)
    f = tc - k0
    i0 = xp.clip(k0.astype(np.int32) - 1, 0, kmax - 1)
    s0 = xp.take_along_axis(S, i0[..., None], -1)[..., 0]
    s1 = xp.take_along_axis(S, (i0 + 1)[..., None], -1)[..., 0]
    tiny = xp.finfo(lam.dtype).tiny
    return xp.log(xp.maximum((1 - f) * s0 + f * s1, tiny))


# --- background remainder after dark counts (censored at zero) -------------------------------------------------------
def remainder_nll(counts, exposure, known_rate, template_rate, scale, *, grad=False):
    """Poisson NLL per bin of off-track (out-of-time) pulse counts with the expected count
    ``exposure * (known_rate + scale * template_rate)``: ``known_rate`` is the physics prediction (dark counts above
    threshold, afterpulses), ``template_rate`` the empirical background shape and ``scale`` (>= 0) the remainder the
    physics leaves (``background_scale``). ``grad=True`` (NumPy) also returns ``d nll / d scale`` per bin."""
    b = backend(counts, exposure, known_rate, template_rate, scale)
    n, T, k, r, s = floating(b, counts, exposure, known_rate, template_rate, scale)
    xp = b.xp
    lam = T * (k + s * r)
    lam_s = xp.where(lam > 0, lam, 1.0)
    nll = lam - xp.where(n > 0, n * xp.log(lam_s), 0.0) + b.gammaln(n + 1)
    nll = xp.where((lam <= 0) & (n > 0), xp.inf, nll)
    if not grad:
        return nll
    if b.jax:
        raise ValueError("grad=True is the NumPy analytic derivative; use jax.grad with JAX inputs")
    return nll, T * r * (1 - n / lam_s)


class Remainder(NamedTuple):
    """Fit of one shared ``scale``. ``censored`` is True when the unconstrained optimum is negative (the physics
    already explains the counts): then ``scale = lower = 0``. ``lower`` and ``upper`` bound the profile interval at
    ``2 dNLL = interval_delta``; ``limit`` is the one-sided upper limit at ``2 dNLL = limit_delta``."""
    scale: float
    censored: bool
    lower: float
    upper: float
    limit: float


def fit_remainder(counts, exposure, known_rate, template_rate, *, interval_delta=1.0, limit_delta=2.705543454):
    """Maximum-likelihood ``scale >= 0`` shared by all bins of :func:`remainder_nll` (NumPy). The NLL is convex in
    ``scale``; the optimum is found by bracketed root finding of its derivative and censored at zero, and the profile
    interval and the one-sided upper limit (default 2 dNLL = 2.71: 95% CL) by root finding of the NLL."""
    from scipy import optimize
    n, T, k, r = (np.broadcast_to(np.asarray(x, np.float64), np.broadcast_shapes(
        *(np.shape(y) for y in (counts, exposure, known_rate, template_rate)))).ravel()
        for x in (counts, exposure, known_rate, template_rate))
    if np.any(n < 0) or np.any(T <= 0) or np.any(k < 0) or np.any(r < 0) or not np.any(T * r > 0):
        raise ValueError("need counts >= 0, exposure > 0, known_rate >= 0, template_rate >= 0 (not all zero)")
    if np.any((n > 0) & (k == 0) & (r == 0)):
        raise ValueError("a bin with counts has neither a physics nor a template rate")

    def f(s):
        return float(remainder_nll(n, T, k, r, s).sum())

    def g(s):
        return float(remainder_nll(n, T, k, r, s, grad=True)[1].sum())

    lo = 0.0
    if not np.all(np.isfinite(remainder_nll(n, T, k, r, 0.0))):     # counts where the physics predicts none
        lo = 1e-300
    if g(lo) >= 0:
        s_hat, censored = 0.0, True
    else:
        hi = max(1.0, n.sum() / (T * r).sum())
        while g(hi) < 0:
            hi *= 2
        s_hat, censored = optimize.brentq(g, lo, hi, xtol=1e-14, rtol=1e-12), False
    f0 = f(s_hat)

    def cross(delta, side):
        target = f0 + 0.5 * delta
        if side < 0:
            if s_hat <= lo or f(lo) <= target:
                return 0.0
            return optimize.brentq(lambda s: f(s) - target, lo, s_hat, xtol=1e-14, rtol=1e-12)
        hi = max(2 * s_hat, 1.0, n.sum() / (T * r).sum())
        while f(hi) < target:
            hi *= 2
        return optimize.brentq(lambda s: f(s) - target, s_hat, hi, xtol=1e-14, rtol=1e-12)

    return Remainder(s_hat, censored, cross(interval_delta, -1), cross(interval_delta, 1), cross(limit_delta, 1))
