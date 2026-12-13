import numpy as np
import pytest

from flatpy import nD

FUNCTIONS = sorted(nD.available_functions.items())
DIMENSIONS = [1, 2, 5]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("name, func", FUNCTIONS)
@pytest.mark.parametrize("d", DIMENSIONS)
def test_single_point_returns_one_value(name, func, d, rng):
    y = func(rng.uniform(size=d))
    assert y.shape == (1,)
    assert y.dtype == np.float64
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("name, func", FUNCTIONS)
@pytest.mark.parametrize("d", DIMENSIONS)
def test_batch_returns_one_value_per_point(name, func, d, rng):
    x = rng.uniform(size=(7, d))
    y = func(x)
    assert y.shape == (7,)
    assert y.dtype == np.float64
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("name, func", FUNCTIONS)
def test_batch_matches_pointwise(name, func, rng):
    x = rng.uniform(size=(5, 3))
    expected = np.concatenate([func(row) for row in x])
    np.testing.assert_allclose(func(x), expected)


@pytest.mark.parametrize("name, func", FUNCTIONS)
def test_accepts_lists(name, func):
    np.testing.assert_allclose(func([[0.2, 0.7]]), func(np.array([0.2, 0.7])))


def test_registry_lists_every_function():
    assert set(nD.available_functions) == {
        "ackley",
        "checkerBoard",
        "diagonal",
        "flatTop",
        "rosenbrock",
        "salomon",
        "schwefel",
        "shekel",
    }
    for name, func in nD.available_functions.items():
        assert func is getattr(nD, name)


# Published optima. Each function maps the unit cube onto its own domain, so
# the known minimizer is mapped back into [0, 1]^d below.


@pytest.mark.parametrize("d", DIMENSIONS)
def test_ackley_global_minimum(d):
    # https://www.sfu.ca/~ssurjano/ackley.html: f(0, ..., 0) = 0; [0, 1] -> [-1, 1]
    np.testing.assert_allclose(nD.ackley(np.full(d, 0.5)), 0, atol=1e-12)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_ackley_minimum_is_global(d, rng):
    assert np.all(nD.ackley(rng.uniform(size=(100, d))) > 0)


def test_ackley_parameters():
    # With a = 0 only the cosine term remains: -exp(mean(cos(c x))) + e.
    x = np.array([[0.75, 0.25]])
    np.testing.assert_allclose(nD.ackley(x, a=0, c=np.pi), np.e - np.exp(0))


@pytest.mark.parametrize("d", [2, 3, 5])
def test_rosenbrock_global_minimum(d):
    # https://www.sfu.ca/~ssurjano/rosen.html: f(1, ..., 1) = 0; [0, 1] -> [-2.4, 2.4]
    x_star = np.full(d, (1 + 2.4) / 4.8)
    np.testing.assert_allclose(nD.rosenbrock(x_star), 0, atol=1e-12)


def test_rosenbrock_matches_reference_value():
    # f(0, 0) = (1 - 0)^2 + 100 (0 - 0^2)^2 = 1
    np.testing.assert_allclose(nD.rosenbrock([0.5, 0.5]), 1)


def test_rosenbrock_is_zero_in_one_dimension():
    # The Rosenbrock sum runs over consecutive pairs, so it is empty for d = 1.
    np.testing.assert_array_equal(nD.rosenbrock(np.linspace(0, 1, 5)[:, None]), 0)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_salomon_global_minimum(d):
    # Jamil & Yang (2013), https://arxiv.org/abs/1308.4008: f(0, ..., 0) = 0;
    # [0, 1] -> [-1, 1]
    np.testing.assert_allclose(nD.salomon(np.full(d, 0.5)), 0, atol=1e-12)


def test_salomon_is_radial():
    # On the unit sphere f = 1 - cos(2 pi) + 0.1 = 0.1.
    x = np.array([[1.0, 0.5], [0.5, 0.0], [0.5, 1.0]])
    np.testing.assert_allclose(nD.salomon(x), 0.1, atol=1e-12)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_schwefel_global_minimum(d):
    # https://www.sfu.ca/~ssurjano/schwef.html: f(420.9687, ...) = 0;
    # [0, 1] -> [-500, 500]
    x_star = np.full(d, (420.9687 + 500) / 1000)
    np.testing.assert_allclose(nD.schwefel(x_star), 0, atol=1e-4 * d)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_schwefel_minimum_is_global(d, rng):
    x_star = np.full(d, (420.9687 + 500) / 1000)
    assert np.all(nD.schwefel(rng.uniform(size=(100, d))) > nD.schwefel(x_star))


@pytest.mark.parametrize("d", DIMENSIONS)
def test_shekel_peaks_at_domain_center(d, rng):
    # flatpy's Shekel is an n-D variant with four foxholes, to be maximized; the
    # deepest (c = 0.25) sits at the domain center. See TASK-93.7 / issue #9.
    center = nD.shekel(np.full(d, 0.5))
    assert center > 1 / 0.25
    assert np.all(nD.shekel(rng.uniform(size=(100, d))) < center)


def test_shekel_foxhole_order():
    # Shallower foxholes (larger c) give lower peaks.
    center, corner, odd_low = nD.shekel([[0.5, 0.5], [1.0, 1.0], [0.1, 0.9]])
    assert center > corner > odd_low > 1


# flatpy's own topology test functions (no published reference).


@pytest.mark.parametrize("d", DIMENSIONS)
def test_decay_inside_and_outside_unit_ball(d):
    np.testing.assert_allclose(nD.decay(np.zeros(d)), 1.1)
    far = np.full(d, 2.0)
    np.testing.assert_allclose(nD.decay(far), 0.1 + 2e-6 * d)


def test_decay_is_continuous_at_unit_sphere():
    inside, outside = nD.decay([[1 - 1e-9, 0.0], [1 + 1e-9, 0.0]])
    np.testing.assert_allclose(inside, outside, atol=1e-6)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("max_count", [1, 2, 3])
def test_diagonal_oscillates_along_diagonal(d, max_count):
    # On the diagonal the envelope is 1 and f = -0.5 cos(2 pi max_count t).
    t = np.linspace(0, 1, 11)
    x = np.repeat(t[:, None], d, axis=1)
    np.testing.assert_allclose(
        nD.diagonal(x, max_count=max_count),
        -0.5 * np.cos(2 * np.pi * max_count * t),
        atol=1e-12,
    )


def test_diagonal_decays_off_diagonal():
    on, off = nD.diagonal([[0.5, 0.5], [0.0, 1.0]], max_count=1)
    assert abs(off) < 0.1 * abs(on)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_checkerboard_sign_pattern(d):
    np.testing.assert_allclose(nD.checkerBoard(np.zeros(d)), 1)
    np.testing.assert_allclose(nD.checkerBoard(np.ones(d)), (-1) ** d)


def test_checkerboard_flips_sign_across_cells():
    values = nD.checkerBoard([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75]])
    assert values[0] > 0 > values[1]
    assert values[2] > 0


def test_flattop_is_checkerboard_times_decay(rng):
    x = rng.uniform(size=(10, 3))
    np.testing.assert_allclose(nD.flatTop(x), nD.checkerBoard(x) * nD.decay(x))
