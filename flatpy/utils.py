import numpy as np
import numpy.typing as npt


def generate_test_grid_2d(resolution: int = 40) -> npt.NDArray[np.float64]:
    """ """
    x, y = np.mgrid[0 : 1 : (resolution * 1j), 0 : 1 : (resolution * 1j)]
    return np.vstack([x.ravel(), y.ravel()]).T


def unpack_2d(
    _x: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Helper function for splitting 2D data into x and y component to make
    equations simpler
    """
    _x = np.atleast_2d(_x)
    x = _x[:, 0]
    y = _x[:, 1]
    return x, y


def gaussian_2d(
    x: npt.NDArray[np.float64], mu: float = 0.75, sigma: float = 0.25
) -> np.float64:
    return np.exp(-sum((x - mu) ** 2 / (2 * sigma**2)))


def add_nonuniform_noise(
    field: npt.NDArray[np.float64], noise_level: float
) -> npt.NDArray[np.float64]:
    epsilon = np.random.uniform(-noise_level, noise_level, field.shape)
    amplitude = np.ones(field.shape)
    for row in range(amplitude.shape[0]):
        y = row / amplitude.shape[0]
        for col in range(amplitude.shape[1]):
            x = col / amplitude.shape[1]
            amplitude[row, col] = gaussian_2d(np.array([x, y]))
    return field + amplitude * epsilon


def add_uniform_noise(
    field: npt.NDArray[np.float64], noise_level: float
) -> npt.NDArray[np.float64]:
    epsilon = np.random.uniform(-noise_level, noise_level, field.shape)
    return field + epsilon


def add_nonparametric_uniform_noise(
    field: npt.NDArray[np.float64],
    noise_level: float,
    outlier_percent: float,
    outlier_distance: float,
) -> npt.NDArray[np.float64]:
    epsilon = np.random.uniform(-noise_level, noise_level, field.shape)
    outlier_mask = np.random.choice(
        a=[True, False],
        size=field.shape,
        p=[outlier_percent, 1 - outlier_percent],
    )
    epsilon[outlier_mask] += outlier_distance
    return field + epsilon


def add_simulated_simplicity(
    field: npt.NDArray[np.float64], epsilon: float = 1e-6
) -> npt.NDArray[np.float64]:
    # TODO: this is not right
    for d in range(len(field.shape)):
        field += epsilon * np.linspace(0, 1, field.shape[d])
    return field
