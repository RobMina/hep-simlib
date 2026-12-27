"""Fitting core for differentiable responses and calibration (spec: docs/calibration.md).

    optimize     damped Gauss-Newton (Fisher scoring) and L-BFGS with fixed parameters, non-finite rollback and
                 per-parameter scale preconditioning; box-limited L-BFGS-B (SciPy) and an active-set Newton polish
    objectives   least squares, Gaussian and Poisson expectations, scalar NLLs; Jacobians by jax.jacfwd at the
                 highest matmul precision, or by central differences without JAX
    channels     per-channel gain and time offset: closed-form profiling (with a shared slope too), Schur elimination
                 of the channel blocks, sum-to-zero gauge, Cramér-Rao errors with the nuisances marginalised
    fisher       covariance from the information, Schur complements, marginal covariances, transforms, the
                 mean-plus-centred-terms gauge matrix; Asimov forecasts: Poisson and chained row information,
                 per-block profiling, weak eigen-directions, block correlations and fixed-block bias
    blockfit     a shared parameter vector and many small nuisance blocks (per event, track or channel): exact
                 block-arrow Hessians of a JAX objective from Hessian-vector products (or the generalized
                 Gauss-Newton matrix of an outer NLL on an inner map), a damped Newton fit with Schur
                 elimination of the blocks, held parameters and nuisances, the covariance with the blocks marginalised
    batched      many small bounded least-squares fits at once on the device: fixed-iteration Levenberg-Marquardt in
                 sine-mapped coordinates, Gauss-Newton polish, edm and Hessian checks (JAX)

NumPy and the standard library; JAX is imported only when a JAX Jacobian is asked for (extra ``jax``), SciPy only by
``lbfgsb`` (extras ``validation``, ``likelihood``). A float64 JAX path needs ``jax_enable_x64``.
"""
from . import batched, blockfit, channels, fisher, objectives, optimize  # noqa: F401
from ._backend import highest_precision, jacobian  # noqa: F401
from .blockfit import (BlockFitResult, BlockTerms, block_covariance, block_terms, check_block_terms,  # noqa: F401
                     fit_blocks, gauss_newton_objective, gauss_newton_terms, jax_objective)
from .channels import (ChannelBlocks, ChannelFitResult, ChannelProblem, Observed, blocks, channel_crb,  # noqa: F401
                       fit_channels, gauge, profile_log_gain, profile_offset, profile_slope)
from .fisher import (block_correlations, chain_information, correlation, covariance, errors,  # noqa: F401
                     fixed_block_bias, marginal_covariance, mean_gauge_matrix, poisson_information, profile_blocks,
                     schur_complement, sequential_assessment, transform, weak_directions)
from .objectives import gaussian, least_squares, poisson, scalar  # noqa: F401
from .optimize import FitResult, GNTerms, gauss_newton, lbfgs, lbfgsb, newton_polish  # noqa: F401
