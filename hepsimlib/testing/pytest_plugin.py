"""pytest hooks for simulation test suites with JAX: bounded memory and tiered test selection.

Use it as a plugin (``pytest -p hepsimlib.testing.pytest_plugin``, or
``pytest_plugins = ["hepsimlib.testing.pytest_plugin"]`` in a top-level conftest) or import the hooks into a
``conftest.py``::

    from hepsimlib.testing.pytest_plugin import (release_jax_caches, pytest_addoption,  # noqa: F401
                                                 pytest_collection_modifyitems, pytest_configure)

- **Memory.** After every test module the JAX compilation caches are cleared and garbage is collected
  (:func:`release_jax_caches`, an autouse module fixture). Without it a suite keeps every compiled XLA program and its
  buffers for the rest of the process. ``XLA_PYTHON_CLIENT_PREALLOCATE`` defaults to false when this module is
  imported, so a test run on a GPU host does not reserve most of the card.
- **Tiers.** ``@pytest.mark.slow`` (large samples, duplicates of a contract another test checks) is skipped unless
  ``--runslow`` is given or ``-m`` selects ``slow``. ``@pytest.mark.weekly`` (tens of minutes) is skipped unless
  ``--runweekly`` is given or ``-m`` selects ``weekly``; ``--runslow`` does not select it. A per-change run passes
  nothing, a nightly run ``--runslow``, a weekly run ``--runweekly -m weekly``.
- **Parameter subsets.** ``@pytest.mark.pr_params("id", ...)`` on a parametrized test keeps only the listed
  parameter ids (the full callspec id, ``a-x1`` for stacked parametrize) in a per-change run; the other ids are
  marked slow, so every case still runs with ``--runslow``.
"""
import gc
import os
import sys

import pytest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def pytest_addoption(parser):
    """Add ``--runslow`` and ``--runweekly``. Each conftest that imports this hook calls it, so a session over several
    test directories calls it more than once: an option already added is left as it is."""
    for name, help_ in (("--runslow", "also run @pytest.mark.slow statistical validations (large samples, GB-scale "
                                      "memory)"),
                        ("--runweekly", "also run @pytest.mark.weekly validations (tens of minutes; not selected by "
                                        "--runslow)")):
        try:
            parser.addoption(name, action="store_true", default=False, help=help_)
        except ValueError:   # added by another conftest in this session
            pass


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: large-sample statistical validation; skipped unless --runslow")
    config.addinivalue_line("markers", "pr_params(*ids): parameter ids kept per PR; the other ids are slow")
    config.addinivalue_line("markers", "weekly: validation too long for the nightly run; skipped unless --runweekly")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    for item in items:
        keep = item.get_closest_marker("pr_params")
        callspec = getattr(item, "callspec", None)
        if keep is not None and callspec is not None and callspec.id not in keep.args:
            item.add_marker(pytest.mark.slow)
    selected = config.getoption("-m") or ""
    runslow = config.getoption("--runslow") or "slow" in selected
    runweekly = config.getoption("--runweekly") or "weekly" in selected
    skip_slow = pytest.mark.skip(reason="slow validation: run with --runslow")
    skip_weekly = pytest.mark.skip(reason="weekly validation: run with --runweekly")
    for item in items:
        if "weekly" in item.keywords:
            if not runweekly:
                item.add_marker(skip_weekly)
        elif "slow" in item.keywords and not runslow:
            item.add_marker(skip_slow)


@pytest.fixture(autouse=True, scope="module")
def release_jax_caches():
    """Drop compiled programs and their buffers when a test module finishes."""
    yield
    jax = sys.modules.get("jax")
    if jax is not None:
        jax.clear_caches()
    gc.collect()


__all__ = ["pytest_addoption", "pytest_configure", "pytest_collection_modifyitems", "release_jax_caches"]
