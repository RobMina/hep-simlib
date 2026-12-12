"""Expected response of table libraries for differentiable fits (spec: docs/calibration.md, 2.4).

    table   TableResponse: steps (position, energy deposit, time) -> expected photoelectrons and arrival-time
            distributions per channel, deterministic, multilinear between cell centres, host (NumPy float64) or
            device (JAX float32/float64); table_fields describes such a table for hepsimlib.library.store
    sampling  cdf_bin: the bin of supplied uniforms in rows of tabulated CDFs (inverse CDF without interpolation),
              a fixed-count vectorised search on the host and its fixed-shape JAX twin

NumPy and the standard library; JAX only for the device copy.
"""
from . import sampling, table  # noqa: F401
from .sampling import cdf_bin, cdf_bin_jax  # noqa: F401
from .table import ChannelResponse, Steps, TableResponse, table_fields  # noqa: F401
