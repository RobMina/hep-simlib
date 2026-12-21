"""Photosensor calibration spectra: expected counts per bin, for binned Poisson fits and Asimov forecasts.

Two spectra of dark (thermally triggered) pulses on one channel, both as functions of the sensor's law parameters, so
that a bias scan can be fitted (or forecast) channel by channel:

- :func:`spe_spectrum`: the charge (or amplitude) spectrum. Each dark pulse starts from one primary avalanche; optical
  cross-talk adds further cells as a branching chain, so the number of fired cells ``n`` follows a Borel distribution
  with parameter ``lam`` (:func:`borel_pmf`, mean ``1 / (1 - lam)``). A pulse of ``n`` cells has a Gaussian charge
  ``pedestal + n gain`` with variance ``sigma0^2 + n sigma1^2`` (electronic noise and cell-to-cell gain spread).
  Optionally a delayed avalanche (an afterpulse or delayed cross-talk) that falls partly inside the charge integration
  adds a fraction ``u`` of one cell's charge to a pulse with probability ``p_delayed``; ``u`` in (0, 1) follows an
  exponential of scale ``tail_scale`` truncated at 1, so every peak gets a tail towards the next one (the continuum
  between the peaks of a charge spectrum integrated over a fixed window).
- :func:`delay_spectrum`: the time from a pulse to the next pulse on the same channel. The next pulse comes from a
  Poisson process of intensity ``rate + p_ap sum_k w_k exp(-t / tau_k) / tau_k``: dark pulses at ``rate`` and
  afterpulses (trapped carriers released with lifetimes ``tau_k``, ``p_ap`` expected afterpulses per pulse). The
  first-arrival survival is ``exp(-rate t - p_ap sum_k w_k (1 - exp(-t / tau_k)))``.

Expected counts per bin are exact differences of the cumulative distributions (no bin-centre approximation). Every
function takes NumPy (float64, needs SciPy) or JAX arrays (their dtype, differentiable), inferred from the inputs; the
Poisson Fisher information of a spectrum is ``hepsimlib.fit.fisher.poisson_information`` of its Jacobian.
"""
import numpy as np

from ._special import backend, floating


def borel_pmf(n, lam):
    """Borel probability of ``n >= 1`` fired cells from one primary with branching parameter ``0 <= lam < 1``:
    ``exp(-lam n) (lam n)^(n - 1) / n!``."""
    b = backend(n, lam)
    n, lam = floating(b, n, lam)
    xp = b.xp
    # lam^(n - 1) as an integer power, so that the value and the derivative are exact at lam = 0 (d p(2) / d lam = 1
    # there); the n = 1 branch is exp(-lam) and its power is lam^1, finite in either branch
    # at lam = 0 by the power form (value and gradient exact); elsewhere in logs (no overflow at large n); each branch
    # is finite wherever it is not selected, so gradients through the where stay finite
    pos = lam > 0
    lam_pos = xp.where(pos, lam, 1.0)
    logp = -lam_pos * n + (n - 1) * xp.log(lam_pos * n) - b.gammaln(n + 1)
    lam_zero = xp.where(pos, 0.0, lam)
    e = xp.where(n == 1, 1.0, n - 1)
    at_zero = xp.where(n <= 2, lam_zero ** e * xp.where(n == 2, 1.0, 0.0), 0.0)     # p(2) = lam + O(lam^2)
    rest = xp.where(pos, xp.exp(logp), at_zero)
    return xp.where(n == 1, xp.exp(-lam), rest)


def _mills_switch(dtype):
    """Argument above which the exGaussian term uses the asymptotic Mills-ratio series (relative truncation error
    ~ 10395 / y^12: 1.5e-7 at 8 for float32, 2.5e-12 at 20 for float64). Below it the log form loses only
    ~eps y^2 / 2 to cancellation."""
    return 8.0 if np.dtype(dtype).itemsize <= 4 else 20.0


_INV_SQRT_2PI = float(1.0 / np.sqrt(2.0 * np.pi))   # a Python float: weakly typed, so it keeps float32 under x64


def _exgauss_cdf(b, x, mu, sd, scale):
    """CDF at ``x`` of a Gaussian (``mu``, ``sd``) plus an independent exponential of mean ``scale >= 0`` (exGaussian).

    ``Phi(z) - phi(z) M(y)`` with ``z = (x - mu) / sd``, ``r = sd / scale``, ``y = r - z`` and the Mills ratio
    ``M(y) = Phi(-y) / phi(y)``. For moderate ``y`` the term is ``exp((y^2 - z^2) / 2 + log Phi(-y))`` (in logs: no
    overflow far left of the peak); above :func:`_mills_switch` it is ``phi(z)`` times the asymptotic series of
    ``M(y)``, which avoids the cancellation of ``y^2 / 2`` against ``log Phi(-y)`` as ``scale -> 0``. ``scale = 0``
    is the Gaussian limit ``Phi(z)`` exactly. Every branch is finite where it is not selected (double where), so
    gradients stay finite."""
    xp = b.xp
    z = (x - mu) / sd
    pos = scale > 0
    r = xp.where(pos, sd / xp.where(pos, scale, 1.0), xp.inf)
    y = r - z
    ysw = _mills_switch(z.dtype)
    small = y <= ysw
    ys = xp.where(small, y, ysw)
    t_small = xp.exp(0.5 * (ys * ys - z * z) + b.log_ndtr(-ys))
    inv = 1.0 / xp.where(small, ysw, y)
    i2 = inv * inv
    mills = inv * (1.0 - i2 * (1.0 - 3.0 * i2 * (1.0 - 5.0 * i2 * (1.0 - 7.0 * i2 * (1.0 - 9.0 * i2)))))
    t_big = xp.exp(-0.5 * z * z) * _INV_SQRT_2PI * mills
    return b.ndtr(z) - xp.where(small, t_small, t_big)


def spe_spectrum(edges, n_pulses, gain, pedestal, sigma0, sigma1, lam, *, n_max=12, p_delayed=None, tail_scale=None):
    """Expected dark-pulse counts per charge bin, ``[..., n_bins]``.

    ``edges`` [n_bins + 1] increasing (charge units of ``gain``); ``n_pulses`` the expected number of dark pulses
    (primaries) in the sample, whatever their charge; ``gain`` the charge of one cell; ``pedestal`` the charge offset;
    ``sigma0`` / ``sigma1`` the noise and per-cell spread; ``lam`` the cross-talk branching parameter. Parameters
    broadcast against each other (a leading batch of channels or bias steps); ``edges`` is shared. Cells beyond
    ``n_max`` are dropped: their Borel mass is lost from the spectrum (small for ``lam`` below ~0.3; check with
    :func:`borel_pmf`). A recording threshold is applied by choosing ``edges`` above it: pulses outside the edges
    are not counted.

    ``p_delayed`` and ``tail_scale`` (given together; both broadcast like the others) add the delayed-charge tail: a
    fraction ``p_delayed`` of the pulses carries an extra ``u gain``, ``u`` exponential with mean ``tail_scale``
    truncated to (0, 1). Each n-cell peak's share is then the Gaussian convolved with that truncated exponential, in
    closed form (two exGaussian CDFs, :func:`_exgauss_cdf`). Domain: ``0 <= p_delayed <= 1`` and ``tail_scale >= 0``
    (``tail_scale = 0`` is the tail-free shape); the NumPy path raises outside it, a JAX fit should keep the parameters
    inside it by its own transform (e.g. bounds, sigmoid, softplus). Approximations: at most one delayed avalanche per
    pulse whatever ``n``, and its partial cell adds no ``sigma1`` share to the width. ``p_delayed=None`` (the
    default) is the model without the tail."""
    if (p_delayed is None) != (tail_scale is None):
        raise ValueError("p_delayed and tail_scale go together (the tail fraction and its mean charge fraction)")
    tail = p_delayed is not None
    args = (edges, n_pulses, gain, pedestal, sigma0, sigma1, lam) + ((p_delayed, tail_scale) if tail else ())
    b = backend(*args)
    cast = floating(b, *args)                                                    # one dtype for every input
    edges, n_pulses, gain, pedestal, sigma0, sigma1, lam = cast[:7]
    xp = b.xp
    if tail:
        p_delayed, tail_scale = cast[7:]
        if not b.jax and (np.any(p_delayed < 0) or np.any(p_delayed > 1) or np.any(tail_scale < 0)):
            raise ValueError("need 0 <= p_delayed <= 1 and tail_scale >= 0")
    ncell = xp.arange(1, n_max + 1, dtype=edges.dtype)                           # [N]
    ex = lambda v: v[..., None, None]                                            # noqa: E731 -> [..., 1, 1]
    pn = borel_pmf(ncell, ex(lam)[..., 0])                                       # [..., N]
    mean = ex(pedestal) + ncell[:, None] * ex(gain)                              # [..., N, 1]
    sd = xp.sqrt(ex(sigma0) ** 2 + ncell[:, None] * ex(sigma1) ** 2)
    cdf = b.ndtr((edges - mean) / sd)                                            # [..., N, n_bins + 1]
    per_n = cdf[..., 1:] - cdf[..., :-1]
    if tail:
        ts = ex(tail_scale)
        pos = ts > 0
        inv_ts = 1.0 / xp.where(pos, ts, 1.0)
        cut = xp.where(pos, xp.exp(-inv_ts), 0.0)                                # P(u > 1) before truncation
        norm = xp.where(pos, -xp.expm1(-inv_ts), 1.0)
        s = ts * ex(gain)                                                        # exponential mean, charge units
        tc = (_exgauss_cdf(b, edges, mean, sd, s) - cut * _exgauss_cdf(b, edges, mean + ex(gain), sd, s)) / norm
        pd = ex(p_delayed)
        per_n = (1.0 - pd) * per_n + pd * (tc[..., 1:] - tc[..., :-1])
    return n_pulses[..., None] * xp.sum(pn[..., :, None] * per_n, axis=-2)


def delay_spectrum(edges, n_pulses, rate, p_ap, taus, weights=None):
    """Expected counts per bin of the delay from a pulse to the next pulse on the same channel, ``[..., n_bins]``.

    ``edges`` [n_bins + 1] increasing, non-negative (time units of ``1 / rate`` and ``taus``); ``n_pulses`` the
    number of starting pulses; ``rate`` the dark-pulse rate; ``p_ap`` the expected number of afterpulses per pulse;
    ``taus`` [K] the trap lifetimes and ``weights`` [K] their shares (default equal, normalised to one). A pulse-finder
    dead time is the first edge: delays below it are not counted. Parameters broadcast (a leading batch)."""
    b = backend(edges, n_pulses, rate, p_ap, taus)
    edges, n_pulses, rate, p_ap, taus = floating(b, edges, n_pulses, rate, p_ap, taus)
    xp = b.xp
    if weights is None:
        weights = xp.ones(taus.shape[-1], taus.dtype)
    weights = xp.asarray(weights, taus.dtype)
    weights = weights / xp.sum(weights, axis=-1, keepdims=True)
    t = edges                                                                    # [n_bins + 1]
    trap = xp.sum(weights[..., None, :] * -xp.expm1(-t[:, None] / taus[..., None, :]), axis=-1)  # [..., n_bins+1]
    surv = xp.exp(-rate[..., None] * t - p_ap[..., None] * trap)
    return n_pulses[..., None] * (surv[..., :-1] - surv[..., 1:])
