"""Likelihood templates for fits that stop before digitization (spec: docs/calibration.md, 2.3).

    detection   detection as a probability: log P(N >= threshold) and log P(N < threshold) for a Poisson expected
                count, stable at both ends, with analytic derivatives; a seen/silent Bernoulli NLL
    censored    the censored per-crossing (seen/silent) likelihood of a log-normal charge and a Gaussian time with
                walk, fitted widths, analytic NumPy gradient; its expected (Fisher) information per crossing
    spectra     single-photoelectron dark-pulse charge spectra with a Borel cross-talk chain, and the delay spectrum
                of the next pulse with afterpulsing: expected counts per bin for binned Poisson fits and forecasts
    arrival     order-statistic (k-th arrival) timing with any delay distribution: tabulated, exponential,
                exponential-Gaussian; windowed, unconditional or conditional
    coincidence k-of-n coincidences of independent detections: the exact Poisson-binomial distribution and
                P(at least k of n)

Every function takes NumPy (computed in float64, needs SciPy: extra ``likelihood``) or JAX arrays (computed in
their dtype, differentiable), inferred from the inputs.
"""
from . import arrival, censored, coincidence, detection, spectra  # noqa: F401
from .arrival import (ExpGaussDelay, ExponentialDelay, TabulatedDelay, arrival_log_cdf,  # noqa: F401
                      first_arrival_logpdf, first_arrival_nll)
from .coincidence import p_at_least, p_at_least_k, poisson_binomial  # noqa: F401
from .censored import CrossingPrediction, Selection, censored_information, censored_nll, p_selected  # noqa: F401
from .detection import (d_log_p_detect, d_log_p_miss, detection_nll, log_p_detect, log_p_miss,  # noqa: F401
                        p_detect)
from .spectra import borel_pmf, delay_spectrum, spe_spectrum  # noqa: F401
