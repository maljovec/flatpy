import numpy as np
import pytest
import scipy.optimize

from flatpy import twoD
from flatpy.utils import generate_test_grid_2d

FUNCTIONS = sorted(twoD.available_functions.items())


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope="module")
def grid():
    # Step 0.005 on [0, 1]^2.
    return generate_test_grid_2d(201)


def grid_argmax(func, grid):
    return grid[np.argmax(func(grid))]


def grid_argmin(func, grid):
    return grid[np.argmin(func(grid))]


@pytest.mark.parametrize("name, func", FUNCTIONS)
def test_single_point_returns_one_value(name, func):
    y = func(np.array([0.3, 0.6]))
    assert y.shape == (1,)
    assert y.dtype == np.float64
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("name, func", FUNCTIONS)
def test_batch_returns_one_value_per_point(name, func, rng):
    y = func(rng.uniform(size=(9, 2)))
    assert y.shape == (9,)
    assert y.dtype == np.float64
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("name, func", FUNCTIONS)
def test_batch_matches_pointwise(name, func, rng):
    x = rng.uniform(size=(5, 2))
    expected = np.concatenate([func(row) for row in x])
    np.testing.assert_allclose(func(x), expected)


@pytest.mark.parametrize("name, func", FUNCTIONS)
def test_extra_dimensions_are_ignored(name, func, rng):
    x = rng.uniform(size=(5, 4))
    np.testing.assert_allclose(func(x), func(x[:, :2]))


def test_registry_lists_every_function():
    assert set(twoD.available_functions) == {
        "gerber",
        "gerber_rotated",
        "gerber_bumpy",
        "gerber_smeared",
        "goldstein_price",
        "hill",
        "hill_sided",
        "himmelblau",
        "hinge",
        "ranjan",
        "ridge",
        "ridge_rounded",
        "strangulation",
    }
    for name, func in twoD.available_functions.items():
        assert func is getattr(twoD, name)


# Published optima, with the unit square mapped onto each function's domain.


def test_goldstein_price_global_minimum(grid):
    # https://www.sfu.ca/~ssurjano/goldpr.html: f(0, -1) = 3; [0, 1] -> [-2, 2]
    np.testing.assert_allclose(twoD.goldstein_price([0.5, 0.25]), 3)
    np.testing.assert_allclose(grid_argmin(twoD.goldstein_price, grid), [0.5, 0.25])


@pytest.mark.parametrize(
    "minimum",
    [(3.0, 2.0), (-2.805118, 3.131312), (-3.779310, -3.283186), (3.584428, -1.848126)],
)
def test_himmelblau_global_minima(minimum):
    # https://en.wikipedia.org/wiki/Himmelblau%27s_function: four zeros;
    # [0, 1] -> [-6, 6]
    x = (np.array(minimum) + 6) / 12
    np.testing.assert_allclose(twoD.himmelblau(x), 0, atol=1e-9)


def test_himmelblau_reference_value():
    # f(0, 0) = (0 + 0 - 11)^2 + (0 + 0 - 7)^2 = 170
    np.testing.assert_allclose(twoD.himmelblau([0.5, 0.5]), 170)


@pytest.mark.parametrize(
    "point, expected", [((0, 0), 0), ((1, 0), 1), ((0, 1), 1), ((1, 1), 3)]
)
def test_ranjan_values(point, expected):
    np.testing.assert_allclose(twoD.ranjan(point), expected)


def test_ranjan_center():
    # Ranjan, Bingham & Michailidis (2008), Example 1: y = x1 + x2 + x1 x2.
    np.testing.assert_allclose(twoD.ranjan([0.5, 0.5]), 1.25)


def test_ranjan_contour_of_interest():
    # S(1.5) is the curve x2 = (1.5 - x1) / (1 + x1).
    x1 = np.linspace(0.5, 1, 11)
    x2 = (1.5 - x1) / (1 + x1)
    np.testing.assert_allclose(twoD.ranjan(np.column_stack([x1, x2])), 1.5)
    np.testing.assert_allclose(twoD.ranjan([0.5, 2 / 3]), 1.5)


def test_ranjan_extrema(grid):
    np.testing.assert_allclose(grid_argmin(twoD.ranjan, grid), [0, 0])
    np.testing.assert_allclose(grid_argmax(twoD.ranjan, grid), [1, 1])


# flatpy's own topology test functions (no published reference).


@pytest.mark.parametrize("func", [twoD.gerber, twoD.gerber_bumpy, twoD.gerber_smeared])
def test_gerber_family_peaks_near_upper_corner_bump(func, grid):
    np.testing.assert_allclose(grid_argmax(func, grid), [0.75, 0.75], atol=0.01)


def test_gerber_has_four_separable_peaks():
    # Value at each bump center is dominated by the two 1-D Gaussians crossing there.
    low_low, low_high, high_low, high_high = twoD.gerber(
        [[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]
    )
    assert high_high > low_high > high_low > low_low


def test_gerber_bumpy_adds_bumps_around_lower_peak():
    x = np.array([[0.15, 0.15], [0.35, 0.35], [0.75, 0.75]])
    difference = twoD.gerber_bumpy(x) - twoD.gerber(x)
    assert np.all(difference[:2] > 1 / 8)
    np.testing.assert_allclose(difference[2], 0, atol=0.01)


def test_gerber_smeared_is_constant_in_y_away_from_ridge():
    x = np.array([[0.4, 0.0], [0.4, 0.3]])
    np.testing.assert_allclose(*twoD.gerber_smeared(x), atol=1e-12)


def test_gerber_rotated_is_gerber_in_rotated_frame():
    theta = np.pi / 6
    u, v = 0.3, 0.6
    x = u * np.cos(theta) - (v - 0.4) * np.sin(theta)
    y = u * np.sin(theta) + (v - 0.4) * np.cos(theta)
    np.testing.assert_allclose(twoD.gerber_rotated([u, v]), twoD.gerber([x, y]))


def test_hill_peak(grid):
    np.testing.assert_allclose(grid_argmax(twoD.hill, grid), [0.55, 0.75])
    np.testing.assert_allclose(twoD.hill([0.55, 0.75]), 1.013)


def test_hill_maximum():
    result = scipy.optimize.minimize(lambda p: -twoD.hill(p)[0], [0.5, 0.5], tol=1e-12)
    np.testing.assert_allclose(result.x, [0.550625, 0.750625], atol=1e-5)
    np.testing.assert_allclose(-result.fun, 1.01301, atol=1e-5)


def test_hill_sided_center_blends_both_hills():
    # alpha = 1/2 at the center, so f = (3 + 1) / 2 + 0.01 (0.5 + 0.5).
    np.testing.assert_allclose(twoD.hill_sided([0.5, 0.5]), 2.01)


def test_hill_sided_sides_differ():
    # The wide hill (sigma 1.25) is on the right, the narrow one on the left.
    left, right = twoD.hill_sided([[0.3, 0.5], [0.7, 0.5]])
    assert right > 2.5
    assert left < 1


def test_hinge_is_absolute_distance_from_crease(rng):
    x = rng.uniform(size=(10, 2))
    np.testing.assert_allclose(twoD.hinge(x), np.abs(x[:, 0] - 0.55))
    np.testing.assert_allclose(twoD.hinge([0.55, 0.9]), 0)
    np.testing.assert_allclose(twoD.hinge([0.0, 0.3]), 0.55)


@pytest.mark.parametrize(
    "func, low", [(twoD.ridge, [0.25, 0.25]), (twoD.ridge_rounded, [0.3, 0.25])]
)
def test_ridge_valley_is_global_minimum(func, low, grid):
    np.testing.assert_allclose(grid_argmin(func, grid), low)
    assert func(low) < -0.45


@pytest.mark.parametrize(
    "func, start, minimizer, minimum",
    [
        (twoD.ridge, [0.25, 0.25], [0.2504, 0.2495], -0.49654),
        (twoD.ridge_rounded, [0.3, 0.25], [0.3005, 0.2494], -0.49630),
    ],
)
def test_ridge_minimum(func, start, minimizer, minimum):
    result = scipy.optimize.minimize(lambda p: func(p)[0], start, tol=1e-12)
    np.testing.assert_allclose(result.x, minimizer, atol=1e-4)
    np.testing.assert_allclose(result.fun, minimum, atol=1e-5)


@pytest.mark.parametrize(
    "func, points, expected",
    [
        (
            twoD.ridge,
            [
                [0.25, 0.25],
                [0.2, 0.3],
                [0.3, 0.2],
                [0.15, 0.35],
                [0.3, 0.3],
                [0.2, 0.2],
            ],
            [-0.496535, -0.415639, -0.418797, -0.242298, -0.041262, -0.043219],
        ),
        (
            twoD.ridge_rounded,
            [
                [0.3, 0.25],
                [0.25, 0.3],
                [0.35, 0.2],
                [0.2, 0.35],
                [0.35, 0.3],
                [0.25, 0.2],
            ],
            [-0.496289, -0.41516, -0.41869, -0.24152, -0.040783, -0.042361],
        ),
    ],
)
def test_ridge_valley_keeps_its_original_shape(func, points, expected):
    # Values from before the valley was rewritten as a standard rotated
    # Gaussian: along the valley the function stays low, across it it rises
    np.testing.assert_allclose(func(points), expected, atol=2e-6)


def test_strangulation_center_peak_and_dips(grid):
    np.testing.assert_allclose(grid_argmax(twoD.strangulation, grid), [0.5, 0.5])
    np.testing.assert_allclose(twoD.strangulation([0.5, 0.5]), 1, atol=1e-12)
    dips = twoD.strangulation([[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]])
    np.testing.assert_allclose(dips, dips[0])
    assert np.all(dips < twoD.strangulation([[0.3, 0.3]]))


def test_local_bumps_peaks_at_four_offsets():
    x = np.array([0.4, 0.6, 0.6, 0.4, 0.5])
    y = np.array([0.4, 0.6, 0.4, 0.6, 0.5])
    values = twoD.local_bumps(x, y)
    np.testing.assert_allclose(values[:4], 0.25, atol=1e-3)
    assert values[4] < 1e-6
