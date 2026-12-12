"""hepsimlib.cells: per-(event, channel) cell sums on the device against a plain NumPy loop."""
import numpy as np
import pytest

from hepsimlib import cells as C

DTYPES = (np.float32, np.float64)


def _loop_cells(event, channel, energy, time, keep, n_channels, n_cells, core_window=None):
    """The cells one at a time: slots in key order, all steps or the steps within the window of the median time."""
    key = event.astype(np.int64) * n_channels + channel.astype(np.int64)
    e, t = energy.astype(np.float64), time.astype(np.float64)
    ukeys = np.unique(key[keep])
    ok, ev, ch = np.zeros(n_cells, bool), np.zeros(n_cells, np.int64), np.zeros(n_cells, np.int64)
    E, T = np.zeros(n_cells), np.zeros(n_cells)
    for i, k in enumerate(ukeys[:n_cells]):
        m = keep & (key == k)
        o = np.argsort(t[m], kind="stable")
        ts, es = t[m][o], e[m][o]
        if core_window is not None:
            med = ts[np.flatnonzero(np.cumsum(es) >= 0.5 * es.sum())[0]]
            core = np.abs(ts - med) <= core_window
            ts, es = ts[core], es[core]
        E[i] = es.sum()
        if E[i] > 0:
            ok[i], ev[i], ch[i], T[i] = True, k // n_channels, k % n_channels, (es * ts).sum() / E[i]
    return ok, ev, ch, E, T, max(len(ukeys) - n_cells, 0)


def _steps(rng, dtype, n=3000, n_ev=40, n_ch=30):
    event = rng.integers(0, n_ev, n).astype(np.int32)
    channel = rng.integers(0, n_ch, n).astype(np.int32)
    energy = rng.exponential(2.0, n)
    time = rng.normal(500.0, 0.5, n) + np.where(rng.random(n) < 0.08, rng.uniform(-60, 120, n), 0.0)   # strays
    keep = rng.random(n) < 0.9
    energy[(event == 3) & (channel == 4)] = 0.0                   # a cell without energy: its slot is not ok
    return event, channel, energy.astype(dtype), time.astype(dtype), keep


@pytest.mark.parametrize("core_window", [None, 6.0])
@pytest.mark.parametrize("n_cells", [2000, 300])                  # 300: overflow, the last cells in key order drop
@pytest.mark.parametrize("dtype", DTYPES)
def test_segment_cells_match_a_loop(x64, dtype, n_cells, core_window):
    import jax.numpy as jnp
    n_ch = 30
    event, channel, energy, time, keep = _steps(np.random.default_rng(5), dtype, n_ch=n_ch)
    got = C.segment_cells_jax(jnp.asarray(event), jnp.asarray(channel), jnp.asarray(energy), jnp.asarray(time),
                              jnp.asarray(keep), n_ch, n_cells, core_window=core_window)
    ok, ev, ch, E, T, over = (np.asarray(a) for a in got)
    want = _loop_cells(event, channel, energy, time, keep, n_ch, n_cells, core_window)
    distinct = len(np.unique((event.astype(np.int64) * n_ch + channel)[keep]))
    assert int(over) == want[5] == max(distinct - n_cells, 0)
    assert (int(over) > 0) == (n_cells < distinct)
    assert E.dtype == T.dtype == np.float64 and ev.dtype == ch.dtype == np.int64
    np.testing.assert_array_equal(ok, want[0])
    np.testing.assert_array_equal(ev, want[1])
    np.testing.assert_array_equal(ch, want[2])
    np.testing.assert_allclose(E, want[3], rtol=1e-12, atol=0)
    np.testing.assert_allclose(T, want[4], rtol=1e-12, atol=0)
    assert not ok[np.flatnonzero((want[1] == 0) & (want[3] == 0))].any()     # the zero-energy cell's slot
    if core_window is not None:
        full = (np.asarray(a) for a in C.segment_cells_jax(
            jnp.asarray(event), jnp.asarray(channel), jnp.asarray(energy), jnp.asarray(time), jnp.asarray(keep),
            n_ch, n_cells))
        ok0, _, _, E0, _, _ = full
        np.testing.assert_array_equal(ok0, ok)
        assert np.all(E <= E0 + 1e-12) and np.any(E < E0)       # the window leaves the stray deposits out


def test_segment_cells_drop_unkept_steps_and_run_under_jit(x64):
    jax = x64
    import jax.numpy as jnp
    event = jnp.asarray([0, 0, 1, 1, 1, 2], jnp.int32)
    channel = jnp.asarray([5, 5, 2, 2, 7, 1], jnp.int32)
    energy = jnp.asarray([1.0, 3.0, 2.0, 2.0, 4.0, 9.0])
    time = jnp.asarray([10.0, 20.0, 5.0, 7.0, 1.0, 3.0])
    keep = jnp.asarray([True, True, True, False, True, False])
    ok, ev, ch, E, T, over = C.segment_cells_jax(event, channel, energy, time, keep, 10, 4)
    assert np.asarray(ok).tolist() == [True, True, True, False] and int(over) == 0
    assert np.asarray(ev).tolist() == [0, 1, 1, 0] and np.asarray(ch).tolist() == [5, 2, 7, 0]
    np.testing.assert_array_equal(np.asarray(E), [4.0, 2.0, 4.0, 0.0])
    np.testing.assert_array_equal(np.asarray(T), [17.5, 5.0, 1.0, 0.0])
    f = jax.jit(C.segment_cells_jax, static_argnames=("n_channels", "n_cells", "core_window"))
    for w in (None, 6.0):
        eager = C.segment_cells_jax(event, channel, energy, time, keep, 10, 2, core_window=w)
        jitted = f(event, channel, energy, time, keep, n_channels=10, n_cells=2, core_window=w)
        for a, b in zip(eager, jitted):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert int(jitted[5]) == 1                                # three cells, two slots


def test_segment_cells_refuse_32_bit_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    try:
        z = jnp.zeros(3)
        with pytest.raises(RuntimeError, match="jax_enable_x64"):
            C.segment_cells_jax(z.astype(jnp.int32), z.astype(jnp.int32), z, z, z > -1, 4, 2)
    finally:
        jax.config.update("jax_enable_x64", previous)
