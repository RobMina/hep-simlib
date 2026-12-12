"""hepsimlib.fit: the shared-slope profile, the mean gauge matrix, box-limited L-BFGS-B and the Newton polish."""
import numpy as np
import pytest

from hepsimlib.fit import channels, fisher, optimize


def _rows(seed=42):
    rng = np.random.default_rng(seed)
    index = np.repeat([0, 1, 2], [10, 17, 26])
    x = rng.uniform(0, 1000, len(index)) + 100 * index
    y = 0.02 + np.array([-0.1, 0.02, 0.08])[index] - 0.0002 * x + rng.normal(0, 0.02, len(index))
    w = rng.uniform(0.5, 2, len(index))
    return index, x, y, w


def test_profile_slope_matches_dense_weighted_least_squares():
    index, x, y, w = _rows()
    slope, intercepts, rms, err = channels.profile_slope(index, 3, x, y, w)
    design = np.column_stack((x, np.eye(3)[index]))
    coef = np.linalg.lstsq(design * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0]
    np.testing.assert_allclose(np.r_[slope, intercepts], coef, atol=1e-12)
    resid = y - intercepts[index] - slope * x
    assert rms == pytest.approx(np.sqrt(np.average(resid**2, weights=w)))
    assert 0 < err < 1e-4
    unweighted = channels.profile_slope(index, 3, x, y)
    np.testing.assert_array_equal(unweighted[1], channels.profile_slope(index, 3, x, y, np.ones(len(x)))[1])


def test_profile_slope_refuses_empty_channels_and_confounded_x():
    index, x, y, w = _rows()
    with pytest.raises(ValueError, match="positive weight"):
        channels.profile_slope(index, 4, x, y, w)
    with pytest.raises(ValueError, match="within-channel"):
        channels.profile_slope(index, 3, 100. * index, y, w)


@pytest.mark.parametrize("n_kinds", [1, 2, 3])
def test_mean_gauge_matrix_reports_means_and_centred_terms(n_kinds):
    n_global, n = 4, 5
    rng = np.random.default_rng(1)
    theta = rng.normal(size=n_global + n_kinds * n)
    T = fisher.mean_gauge_matrix(n_global, n, n_kinds)
    assert T.shape == (n_global + n_kinds * (n + 1), n_global + n_kinds * n)
    out = T @ theta
    np.testing.assert_array_equal(out[:n_global], theta[:n_global])
    for k in range(n_kinds):
        terms = theta[n_global + k * n:n_global + (k + 1) * n]
        r = n_global + k * (n + 1)
        assert out[r] == pytest.approx(terms.mean())
        np.testing.assert_allclose(out[r + 1:r + 1 + n], terms - terms.mean(), atol=1e-15)


def _quadratic(center, curvature):
    center, curvature = np.asarray(center, float), np.asarray(curvature, float)

    def value_and_grad(t):
        d = t - center
        return 0.5 * float(np.sum(curvature * d * d)), curvature * d
    return value_and_grad


def test_lbfgsb_solves_inside_the_box_and_holds_fixed_parameters():
    pytest.importorskip("scipy")
    vg = _quadratic([1., -2., 3.], [4., 1., 9.])
    free = np.array([True, False, True])
    theta, result, at_bound = optimize.lbfgsb(vg, np.zeros(3), free, np.array([0.5, 1 / 3]),
                                              limits={2: (-10., 10.)}, snap=(2,))
    np.testing.assert_allclose(theta, [1., 0., 3.], atol=1e-6)
    assert theta[1] == 0. and at_bound == [] and result.success


def test_lbfgsb_snaps_a_parameter_pushed_against_its_edge():
    pytest.importorskip("scipy")
    vg = _quadratic([1., 5.], [1., 1.])
    theta, _, at_bound = optimize.lbfgsb(vg, np.zeros(2), np.array([True, True]), np.ones(2),
                                         limits={1: (-2., 2.)}, snap=(1,))
    assert at_bound == [1] and theta[1] == 2.
    assert theta[0] == pytest.approx(1., abs=1e-6)


def _polish_problem(center):
    vg = _quadratic(center, [2., 3.])
    return (lambda t: vg(t)[0]), (lambda t: vg(t)[1]), (lambda t, free: np.diag([2., 3.]))


def test_newton_polish_reaches_a_quadratic_minimum_and_keeps_the_input():
    value, grad, hessian = _polish_problem([0.5, -0.25])
    start = np.array([0.4, -0.2])
    theta, pinned = optimize.newton_polish(value, grad, hessian, start, np.array([True, True]))
    np.testing.assert_allclose(theta, [0.5, -0.25], atol=1e-15)
    assert pinned == [] and start.tolist() == [0.4, -0.2]


def test_newton_polish_pins_a_parameter_that_would_leave_its_box():
    value, grad, hessian = _polish_problem([0.5, 3.])
    theta, pinned = optimize.newton_polish(value, grad, hessian, np.zeros(2), np.array([True, True]),
                                           limits={1: (-1., 1.)})
    assert pinned == [1] and theta[1] == 1.
    assert theta[0] == pytest.approx(0.5)


def test_covariance_of_the_free_block_and_its_failure():
    H = np.array([[4., 1., 0.], [1., 3., 0.], [0., 0., -1.]])
    cov = fisher.covariance(H, fixed=np.array([False, False, True]))
    np.testing.assert_allclose(cov[:2, :2], np.linalg.inv(H[:2, :2]), atol=1e-15)
    assert np.all(cov[2] == 0)
    assert np.isnan(fisher.covariance(H)).all()


def test_lbfgsb_snaps_at_the_lower_edge_skips_held_parameters_and_takes_options():
    pytest.importorskip("scipy")
    vg = _quadratic([-5., -5.], [1., 1.])
    theta, result, at_bound = optimize.lbfgsb(vg, np.zeros(2), np.array([True, False]), np.ones(1),
                                              limits={0: (-2., 2.), 1: (-2., 2.)}, snap=(0, 1),
                                              options={"maxiter": 50})
    assert at_bound == [0] and theta[0] == -2. and theta[1] == 0.
    with pytest.raises(ValueError, match="snap"):
        optimize.lbfgsb(vg, np.zeros(2), np.array([True, True]), np.ones(2), snap=(1,))


def test_newton_polish_stops_on_an_increase_and_on_a_singular_hessian():
    value, grad, _ = _polish_problem([0.5, -0.25])
    start = np.array([0.4, -0.2])
    theta, pinned = optimize.newton_polish(value, grad, lambda t, free: -np.diag([2., 3.]), start,
                                           np.array([True, True]))   # a wrong-sign Hessian steps uphill
    np.testing.assert_array_equal(theta, start)
    theta, pinned = optimize.newton_polish(value, grad, lambda t, free: np.zeros((2, 2)), start,
                                           np.array([True, True]))
    np.testing.assert_array_equal(theta, start)
    assert pinned == []
