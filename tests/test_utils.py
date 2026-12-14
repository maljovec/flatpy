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


def test_add_simulated_simplicity_breaks_ties(field):
    result = utils.add_simulated_simplicity(field)
    assert result.shape == (4, 4)
    assert len(np.unique(result)) > 1
    assert np.all(np.abs(result) <= 2e-6)


def test_add_simulated_simplicity_modifies_in_place(field):
    assert utils.add_simulated_simplicity(field) is field


def test_add_simulated_simplicity_varies_only_along_last_axis(field):
    result = utils.add_simulated_simplicity(field)
    np.testing.assert_allclose(result, np.broadcast_to(result[0], result.shape))
    np.testing.assert_allclose(result[0], 2e-6 * np.linspace(0, 1, 4))


def test_add_simulated_simplicity_rejects_mismatched_axes():
    with pytest.raises(ValueError):
        utils.add_simulated_simplicity(np.zeros((3, 4)))
