"""Likelihood templates for fits that stop before digitization (spec: docs/calibration.md, 2.3).

    detection   detection as a probability: log P(N >= threshold) and log P(N < threshold) for a Poisson expected
                count, stable at both ends, with analytic derivatives; a seen/silent Bernoulli NLL; a continuous
                effective threshold (regularized incomplete gamma, exact derivatives in the threshold), the
                pulse-efficiency turn-on (threshold jitter, plateau), the Borel dark-pulse tail at a continuous
                threshold, and the background remainder after the physics rates (censored at zero)
    censored    the censored per-crossing (seen/silent) likelihood of a log-normal charge and a Gaussian time with
                walk, fitted widths, analytic NumPy gradient; its expected (Fisher) information per crossing; a charge-only
                seen/silent term with an in-gate background admixture (censored_charge_nll)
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
from .censored import (CrossingPrediction, Selection, censored_charge_nll, censored_information,  # noqa: F401
                       censored_nll, p_selected)
from .detection import (Remainder, d_log_p_continuous, d_log_p_detect, d_log_p_miss, detection_nll,  # noqa: F401
                        fit_remainder, log_p_borel_at_least, log_p_detect, log_p_detect_continuous, log_p_miss,
                        log_p_miss_continuous, p_detect, remainder_nll, turn_on_logs, turn_on_nll)
from .spectra import borel_pmf, delay_spectrum, spe_spectrum  # noqa: F401
