"""Helpers for sampling the test functions and perturbing their values."""

import numpy as np
import numpy.typing as npt


def generate_test_grid_2d(resolution: int = 40) -> npt.NDArray[np.float64]:
    """Return a regular grid of points over the unit square.

    Parameters
    ----------
    resolution : int
        The number of evenly spaced values per axis, including 0 and 1.

    Returns
    -------
    numpy.ndarray
        The grid points, shape ``(resolution**2, 2)``, one point per row. The
        first coordinate varies slowest.
    """
    x, y = np.mgrid[0 : 1 : (resolution * 1j), 0 : 1 : (resolution * 1j)]
    return np.vstack([x.ravel(), y.ravel()]).T


def unpack_2d(
    _x: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Split points into their first and second coordinates.

    Parameters
    ----------
    _x : array_like
        Points with at least two coordinates, shape ``(n, d)`` or ``(d,)``.
        Coordinates after the second are ignored.

    Returns
    -------
    x, y : numpy.ndarray
        The first and second coordinates, each of shape ``(n,)``.
    """
    _x = np.atleast_2d(_x)
    x = _x[:, 0]
    y = _x[:, 1]
    return x, y


def gaussian_2d(
    x: npt.NDArray[np.float64], mu: float = 0.75, sigma: float = 0.25
) -> np.float64:
    r"""Evaluate an unnormalized isotropic Gaussian at one point.

    .. math::

        g(x) = \exp\left(-\sum_i \frac{(x_i - \mu)^2}{2 \sigma^2}\right).

    Parameters
    ----------
    x : numpy.ndarray
        One point, shape ``(d,)``. The sum runs over the first axis.
    mu : float
        The center, the same in every coordinate.
    sigma : float
        The standard deviation.

    Returns
    -------
    numpy.float64
        The value, which is 1 at the center.
    """
    return np.exp(-sum((x - mu) ** 2 / (2 * sigma**2)))


def add_nonuniform_noise(
    field: npt.NDArray[np.float64], noise_level: float
) -> npt.NDArray[np.float64]:
    """Add uniform noise scaled by a Gaussian envelope to a 2-D field.

    Each value gets noise drawn from ``uniform(-noise_level, noise_level)``,
    times :func:`gaussian_2d` (with its defaults ``mu=0.75``, ``sigma=0.25``)
    evaluated at ``(col / n_cols, row / n_rows)``, so the noise is strongest
    near column and row fraction 0.75.

    Parameters
    ----------
    field : numpy.ndarray
        A 2-D array of function values, indexed ``[row, col]``.
    noise_level : float
        The largest absolute noise before scaling.

    Returns
    -------
    numpy.ndarray
        A new array with the noise added. Uses NumPy's global random state.
    """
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
    """Add noise drawn from ``uniform(-noise_level, noise_level)`` to a field.

    Parameters
    ----------
    field : numpy.ndarray
        An array of function values, of any shape.
    noise_level : float
        The largest absolute noise.

    Returns
    -------
    numpy.ndarray
        A new array with the noise added. Uses NumPy's global random state.
    """
    epsilon = np.random.uniform(-noise_level, noise_level, field.shape)
    return field + epsilon


def add_nonparametric_uniform_noise(
    field: npt.NDArray[np.float64],
    noise_level: float,
    outlier_percent: float,
    outlier_distance: float,
) -> npt.NDArray[np.float64]:
    """Add uniform noise plus occasional outliers to a field.

    Every value gets noise drawn from ``uniform(-noise_level, noise_level)``;
    in addition, each value independently becomes an outlier with probability
    ``outlier_percent`` and is shifted up by ``outlier_distance``.

    Parameters
    ----------
    field : numpy.ndarray
        An array of function values, of any shape.
    noise_level : float
        The largest absolute noise.
    outlier_percent : float
        The probability, in ``[0, 1]``, that a value is an outlier (a
        fraction, not a percentage).
    outlier_distance : float
        The shift added to each outlier.

    Returns
    -------
    numpy.ndarray
        A new array with the noise added. Uses NumPy's global random state.
    """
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
    """Add a tiny ramp to a field to break ties between equal values.

    For each axis ``k`` of ``field``, adds
    ``epsilon * np.linspace(0, 1, field.shape[k])``. Each ramp broadcasts
    along the last axis, so the total offset varies only along the last axis.

    Parameters
    ----------
    field : numpy.ndarray
        An array of function values. Every axis must have length 1 or the
        length of the last axis, or NumPy raises ``ValueError`` when
        broadcasting.
    epsilon : float
        The height of each ramp.

    Returns
    -------
    numpy.ndarray
        ``field`` itself, modified in place.

    Notes
    -----
    This only partly implements simulated simplicity: values that tie along
    any axis but the last stay tied.
    """
    # TODO: this is not right
    for d in range(len(field.shape)):
        field += epsilon * np.linspace(0, 1, field.shape[d])
    return field
