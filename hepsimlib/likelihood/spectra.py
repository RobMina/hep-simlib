"""Photosensor calibration spectra: expected counts per bin, for binned Poisson fits and Asimov forecasts.

Two spectra of dark (thermally triggered) pulses on one channel, both as functions of the sensor's law parameters, so
that a bias scan can be fitted (or forecast) channel by channel:

- :func:`spe_spectrum`: the charge (or amplitude) spectrum. Each dark pulse starts from one primary avalanche; optical
  cross-talk adds further cells as a branching chain, so the number of fired cells ``n`` follows a Borel distribution
  with parameter ``lam`` (:func:`borel_pmf`, mean ``1 / (1 - lam)``). A pulse of ``n`` cells has a Gaussian charge
  ``pedestal + n gain`` with variance ``sigma0^2 + n sigma1^2`` (electronic noise and cell-to-cell gain spread).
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


def spe_spectrum(edges, n_pulses, gain, pedestal, sigma0, sigma1, lam, *, n_max=12):
    """Expected dark-pulse counts per charge bin, ``[..., n_bins]``.

    ``edges`` [n_bins + 1] increasing (charge units of ``gain``); ``n_pulses`` the expected number of dark pulses
    (primaries) in the sample, whatever their charge; ``gain`` the charge of one cell; ``pedestal`` the charge offset;
    ``sigma0`` / ``sigma1`` the noise and per-cell spread; ``lam`` the cross-talk branching parameter. Parameters
    broadcast against each other (a leading batch of channels or bias steps); ``edges`` is shared. Cells beyond
    ``n_max`` are dropped: their Borel mass is lost from the spectrum (small for ``lam`` below ~0.3; check with
    :func:`borel_pmf`). A recording threshold is applied by choosing ``edges`` above it: pulses outside the edges
    are not counted."""
    b = backend(edges, n_pulses, gain, pedestal, sigma0, sigma1, lam)
    edges, n_pulses, gain, pedestal, sigma0, sigma1, lam = floating(b, edges, n_pulses, gain, pedestal, sigma0,
                                                                    sigma1, lam)
    xp = b.xp
    ncell = xp.arange(1, n_max + 1, dtype=edges.dtype)                           # [N]
    ex = lambda v: v[..., None, None]                                            # noqa: E731 -> [..., 1, 1]
    pn = borel_pmf(ncell, ex(lam)[..., 0])                                       # [..., N]
    mean = ex(pedestal) + ncell[:, None] * ex(gain)                              # [..., N, 1]
    sd = xp.sqrt(ex(sigma0) ** 2 + ncell[:, None] * ex(sigma1) ** 2)
    cdf = b.ndtr((edges - mean) / sd)                                            # [..., N, n_bins + 1]
    per_n = cdf[..., 1:] - cdf[..., :-1]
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
