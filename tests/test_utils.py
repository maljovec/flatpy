import numpy as np
import pytest

from flatpy import utils


@pytest.fixture
def field():
    return np.zeros((4, 4))


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.mark.parametrize("resolution", [2, 5, 40])
def test_generate_test_grid_2d(resolution):
    grid = utils.generate_test_grid_2d(resolution)
    assert grid.shape == (resolution**2, 2)
    assert grid.min() == 0
    assert grid.max() == 1
    assert len(np.unique(grid[:, 0])) == resolution


def test_generate_test_grid_2d_default_resolution():
    assert utils.generate_test_grid_2d().shape == (1600, 2)


def test_unpack_2d_single_point():
    x, y = utils.unpack_2d([0.1, 0.2])
    np.testing.assert_array_equal(x, [0.1])
    np.testing.assert_array_equal(y, [0.2])


def test_unpack_2d_batch():
    x, y = utils.unpack_2d(np.array([[0.1, 0.2, 9.0], [0.3, 0.4, 9.0]]))
    np.testing.assert_array_equal(x, [0.1, 0.3])
    np.testing.assert_array_equal(y, [0.2, 0.4])


def test_gaussian_2d():
    assert utils.gaussian_2d(np.array([0.75, 0.75])) == 1
    np.testing.assert_allclose(
        utils.gaussian_2d(np.array([0.0, 0.0]), mu=0.0, sigma=1.0), 1
    )
    np.testing.assert_allclose(
        utils.gaussian_2d(np.array([1.0, 0.0]), mu=0.0, sigma=1.0), np.exp(-0.5)
    )


def test_add_uniform_noise_is_bounded(field):
    noisy = utils.add_uniform_noise(field, 0.1)
    assert noisy.shape == field.shape
    assert np.all(np.abs(noisy) <= 0.1)
    assert np.any(noisy != 0)


def test_add_nonuniform_noise_is_bounded_by_gaussian_envelope(field):
    noisy = utils.add_nonuniform_noise(field, 0.1)
    assert noisy.shape == field.shape
    for row in range(4):
        for col in range(4):
            envelope = utils.gaussian_2d(np.array([col / 4, row / 4]))
            assert abs(noisy[row, col]) <= 0.1 * envelope


def test_add_nonparametric_uniform_noise_outliers(field):
    noisy = utils.add_nonparametric_uniform_noise(field, 0.1, 0.5, 10)
    outliers = noisy > 5
    assert np.any(outliers)
    assert np.any(~outliers)
    assert np.all(np.abs(noisy[~outliers]) <= 0.1)
    assert np.all(np.abs(noisy[outliers] - 10) <= 0.1)


def test_add_nonparametric_uniform_noise_without_outliers(field):
    noisy = utils.add_nonparametric_uniform_noise(field, 0.1, 0.0, 10)
    assert np.all(np.abs(noisy) <= 0.1)


def flat_top():
    # A 7x7 bump with a 3x3 flat top, then rings of 2s and 1s
    rows, cols = np.indices((7, 7))
    distance = np.maximum(np.abs(rows - 3), np.abs(cols - 3))
    return np.minimum(3, 4 - distance).astype(float)


def strict_maxima(field):
    padded = np.pad(field, 1, constant_values=-np.inf)
    rows, cols = field.shape
    is_max = np.ones(field.shape, dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                neighbor = padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
                is_max &= field > neighbor
    return list(zip(*np.nonzero(is_max)))


@pytest.mark.parametrize("shape", [(7,), (3, 5), (5, 3), (2, 3, 4)])
def test_add_simulated_simplicity_makes_every_value_distinct(shape):
    result = utils.add_simulated_simplicity(np.zeros(shape))
    assert result.shape == shape
    assert len(np.unique(result)) == result.size


def test_add_simulated_simplicity_orders_ties_by_index():
    result = utils.add_simulated_simplicity(np.zeros((3, 4)))
    assert np.all(np.diff(result.ravel()) > 0)
    assert np.all(result < 1e-6)


def test_add_simulated_simplicity_keeps_the_order_of_distinct_values():
    field = (
        np.random.default_rng(0)
        .permutation(np.repeat(np.arange(10.0), 5))
        .reshape(5, 10)
    )
    result = utils.add_simulated_simplicity(field)
    assert np.all(np.floor(result) == field)


def test_add_simulated_simplicity_gives_a_flat_top_one_maximum():
    field = flat_top()
    assert strict_maxima(field) == []
    assert strict_maxima(utils.add_simulated_simplicity(field)) == [(4, 4)]


def test_add_simulated_simplicity_leaves_its_input_unchanged():
    field = flat_top()
    result = utils.add_simulated_simplicity(field)
    assert result is not field
    np.testing.assert_array_equal(field, flat_top())


def test_add_simulated_simplicity_rejects_epsilon_larger_than_a_gap():
    with pytest.raises(ValueError, match="smallest gap"):
        utils.add_simulated_simplicity(np.array([0.0, 1e-7, 1e-7]))


def test_add_simulated_simplicity_rejects_epsilon_lost_to_rounding():
    with pytest.raises(ValueError, match="too small"):
        utils.add_simulated_simplicity(np.full(4, 1e12))
