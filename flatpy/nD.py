"""Scalar test functions defined for points in any number of dimensions.

Every function takes points in the unit hypercube :math:`[0, 1]^d`, one point
per row, and returns one value per point. Functions with a published reference
domain map the unit hypercube onto that domain before evaluating, as each
docstring describes.
"""

import math
import warnings

import numpy as np
import numpy.typing as npt
import scipy.optimize


def ackley(
    x: npt.ArrayLike, a: float = 20, b: float = 0.2, c: float = 2 * math.pi
) -> npt.NDArray[np.float64]:
    r"""Ackley function, rescaled to the unit hypercube.

    .. math::

        f(z) = -a \exp\left(-b \sqrt{\frac{1}{d} \sum_{i=1}^d z_i^2}\right)
               - \exp\left(\frac{1}{d} \sum_{i=1}^d \cos(c z_i)\right) + a + e,
        \qquad z = 2x - 1.

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``.
    a, b, c : float
        The Ackley parameters; the defaults are the usual 20, 0.2 and
        :math:`2\pi`.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Each coordinate is mapped from :math:`[0, 1]` onto :math:`[-1, 1]`. This is
    a rescaling: the reference domain is :math:`[-32.768, 32.768]^d`, so far
    fewer of the cosine ripples fall inside the domain. Otherwise the formula
    matches the reference.

    Global minimum :math:`f = 0` at :math:`x = (0.5, \dots, 0.5)`, the image of
    the reference minimizer :math:`z = 0`.

    References
    ----------
    - Virtual Library of Simulation Experiments (VLSE), Ackley function,
      https://www.sfu.ca/~ssurjano/ackley.html
    - D. H. Ackley, *A Connectionist Machine for Genetic Hillclimbing*,
      Kluwer, 1987.
    """
    x = 2 * np.atleast_2d(x) - 1
    d = x.shape[1]

    sum1 = 0
    sum2 = 0
    for ii in range(d):
        xi = x[:, ii]
        sum1 = sum1 + xi**2
        sum2 = sum2 + np.cos(c * xi)

    term1 = -a * np.exp(-b * np.sqrt(sum1 / d))
    term2 = -np.exp(sum2 / d)

    y = term1 + term2 + a + np.exp(1)
    return y


def decay(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Compactly supported radial bump centered on the origin.

    .. math::

        f(x) = 0.1 + \varepsilon(x) +
        \begin{cases}
            (1 - r^3)^3 & r \le 1 \\
            0 & r > 1
        \end{cases},
        \qquad r = \lVert x \rVert_2,
        \qquad \varepsilon(x) = 10^{-6} \sum_{i=1}^d x_i.

    The :math:`(1 - r^3)^3` term is the tricube kernel. The tiny linear term
    :math:`\varepsilon` breaks ties on the flat region outside the unit ball.

    Parameters
    ----------
    x : array_like
        Points, shape ``(n, d)`` or ``(d,)``. No rescaling is applied, so on
        :math:`[0, 1]^d` the bump occupies the corner nearest the origin.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Maximum :math:`f = 1.1` at the origin. Original to flatpy.
    """
    x = np.atleast_2d(x)
    d = x.shape[1]
    eps = np.zeros(x.shape[0])
    for i in range(d):
        eps += x[:, i] * 1e-6

    dist = np.zeros(x.shape[0])
    for i in range(d):
        dist += x[:, i] ** 2
    dist = np.sqrt(dist)
    ans = 0.1 + eps
    indices = np.where(dist <= 1)
    ans[indices] = 0.1 + (1 - dist[indices] ** 3) ** 3 + eps[indices]
    return ans


def diagonal(x: npt.ArrayLike, max_count: int = 3) -> npt.NDArray[np.float64]:
    r"""Oscillation along the main diagonal with a Gaussian envelope across it.

    .. math::

        f(x) = \frac{1}{2} \sin\left(\frac{\pi}{2}
               + \pi \left((2m + 1) \bmod 2\right) + 2 \pi m t\right)
               \cdot 0.001^{\rho^2 / \sqrt{d}},

    where :math:`m` is ``max_count``, :math:`t = \frac{1}{d} \sum_i x_i` is the
    position along the diagonal and
    :math:`\rho^2 = \lVert x \rVert^2 - d\,t^2` is the squared distance from
    :math:`x` to the diagonal. For integer :math:`m` the sine term equals
    :math:`-\frac{1}{2} \cos(2 \pi m t)`.

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``. No rescaling
        is applied.
    max_count : int
        The number of maxima along the diagonal.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    For integer ``max_count`` :math:`m \ge 1`, the maxima :math:`f = 0.5` lie
    on the diagonal at :math:`t = (k + \frac{1}{2}) / m` for
    :math:`k = 0, \dots, m - 1`, and the minima :math:`f = -0.5` lie on the
    diagonal at :math:`t = k / m` for :math:`k = 0, \dots, m`.

    This is the synthetic function described, without a formula, in Section 5
    of Gerber et al. (2010): a diagonal sine of amplitude 0.5 whose frequency
    is set by the number of maxima, times a Gaussian kernel orthogonal to the
    diagonal. The ``diagonal`` data set in Gerber's ``msr`` R package uses a
    different envelope, :math:`\exp(-4 \rho^2 / d)`, and a frequency
    parameter that counts half periods rather than maxima.

    References
    ----------
    - S. Gerber, P.-T. Bremer, V. Pascucci and R. Whitaker, "Visual
      exploration of high dimensional scalar functions", *IEEE Transactions
      on Visualization and Computer Graphics* 16(6):1271--1280, 2010,
      doi:10.1109/TVCG.2010.213.
    - S. Gerber and K. Potter, "Data analysis with the Morse-Smale complex:
      the msr package for R", *Journal of Statistical Software* 50(2), 2012.
    """
    x = np.atleast_2d(x)
    d = x.shape[1]

    summand = 0
    sum_squared = 0

    for i in range(d):
        summand += x[:, i]
        sum_squared += x[:, i] ** 2

    diag_dist = np.exp(((sum_squared) - summand**2 / d) * np.log(0.001) / np.sqrt(d))
    func = 0.5 * np.sin(
        0.5 * math.pi
        + math.pi * ((2 * max_count + 1) % 2)
        + math.pi * 0.5 * (4 * max_count) * (summand) / d
    )

    return diag_dist * func


def checkerBoard(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Checkerboard of flat-topped cells of alternating sign.

    .. math::

        f(x) = \prod_{i=1}^d \operatorname{sgn}\left(\cos(\pi x_i)\right)
               \left|\cos(\pi x_i)\right|^{1/7}.

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    The planes :math:`x_i = 0.5` split :math:`[0, 1]^d` into :math:`2^d` cells
    whose signs alternate; the exponent :math:`1/7` flattens the top of each
    cell. The extrema are at the vertices of the hypercube: :math:`f = 1`
    where an even number of coordinates are 1 and :math:`f = -1` where an odd
    number are. Original to flatpy.
    """
    x = np.atleast_2d(x)
    d = x.shape[1]

    periodicTerm = np.ones(x.shape[0])
    for i in range(d):
        sgn = np.cos(x[:, i] * math.pi) / abs(np.cos(x[:, i] * math.pi))
        periodicTerm *= sgn * abs(np.cos(x[:, i] * math.pi)) ** (1 / 7.0)
    return periodicTerm


def flatTop(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Product of :func:`checkerBoard` and :func:`decay`.

    .. math::

        f(x) = \mathrm{checkerBoard}(x) \cdot \mathrm{decay}(x).

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Maximum :math:`f = 1.1` at the origin. Original to flatpy.
    """
    return checkerBoard(x) * decay(x)


def rosenbrock(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Rosenbrock function, rescaled to the unit hypercube.

    .. math::

        f(z) = \sum_{i=1}^{d-1} \left[100 (z_{i+1} - z_i^2)^2 + (1 - z_i)^2\right],
        \qquad z = 4.8 x - 2.4.

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d` with :math:`d \ge 2`, shape ``(n, d)`` or
        ``(d,)``.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Raises
    ------
    ValueError
        If the points have fewer than two coordinates, since the sum runs over
        consecutive pairs of coordinates.

    Notes
    -----
    Each coordinate is mapped from :math:`[0, 1]` onto :math:`[-2.4, 2.4]`.
    This is a rescaling: VLSE uses :math:`[-5, 10]^d` or
    :math:`[-2.048, 2.048]^d`. Otherwise the formula matches the reference.

    Global minimum :math:`f = 0` at :math:`x = (3.4 / 4.8, \dots, 3.4 / 4.8)
    \approx (0.7083, \dots, 0.7083)`, the image of :math:`z = (1, \dots, 1)`.

    References
    ----------
    - VLSE, Rosenbrock function, https://www.sfu.ca/~ssurjano/rosen.html
    - M. Jamil and X.-S. Yang, "A literature survey of benchmark functions
      for global optimization problems", 2013, arXiv:1308.4008, function 105.
    - H. H. Rosenbrock, "An automatic method for finding the greatest or
      least value of a function", *The Computer Journal* 3(3):175--184, 1960.
    """
    x = 4.8 * np.atleast_2d(x) - 2.4
    if x.shape[1] < 2:
        raise ValueError(
            f"rosenbrock needs at least 2 dimensions, got {x.shape[1]}: it sums "
            "over consecutive pairs of coordinates"
        )
    return scipy.optimize.rosen(x.T)


def salomon(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Salomon function, rescaled to the unit hypercube.

    .. math::

        f(z) = 1 - \cos(2 \pi \lVert z \rVert_2) + 0.1 \lVert z \rVert_2,
        \qquad z = 2x - 1.

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Each coordinate is mapped from :math:`[0, 1]` onto :math:`[-1, 1]`. This is
    a rescaling: the reference domain is :math:`[-100, 100]^d`. Otherwise the
    formula matches the reference.

    Global minimum :math:`f = 0` at :math:`x = (0.5, \dots, 0.5)`, the image of
    :math:`z = 0`.

    References
    ----------
    - M. Jamil and X.-S. Yang, "A literature survey of benchmark functions
      for global optimization problems", 2013, arXiv:1308.4008, function 110.
    - R. Salomon, "Re-evaluating genetic algorithm performance under
      coordinate rotation of benchmark functions", *BioSystems*
      39(3):263--278, 1996.
    """
    x = 2 * np.atleast_2d(x) - 1
    d = x.shape[1]

    summand = 0
    for i in range(d):
        summand += x[:, i] ** 2
    summand = np.sqrt(summand)
    return 1 - np.cos(2 * math.pi * summand) + 0.1 * summand


def schwefel(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Schwefel function on its reference domain.

    .. math::

        f(z) = 418.9829\,d - \sum_{i=1}^d z_i \sin\left(\sqrt{|z_i|}\right),
        \qquad z = 1000 x - 500.

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Each coordinate is mapped from :math:`[0, 1]` onto the reference domain
    :math:`[-500, 500]`, so this matches the reference exactly.

    Global minimum :math:`f \approx 0` at :math:`x \approx (0.9209687, \dots)`,
    the image of :math:`z = (420.9687, \dots, 420.9687)`. Because the constant
    418.9829 is rounded, the value there is about :math:`1.3 \times 10^{-5}`
    per dimension rather than exactly 0.

    References
    ----------
    - VLSE, Schwefel function, https://www.sfu.ca/~ssurjano/schwef.html
    - H.-P. Schwefel, *Numerical Optimization of Computer Models*, Wiley, 1981.
    """
    x = 1000 * np.atleast_2d(x) - 500
    d = x.shape[1]

    retValue = 418.9829 * d
    for i in range(d):
        retValue -= x[:, i] * np.sin(np.sqrt(abs(x[:, i])))
    return retValue


def modified_shekel(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""flatpy's modified Shekel foxholes, defined in any dimension.

    .. math::

        f(z) = \sum_{i=1}^{4} \frac{1}{c_i + \lVert z - a_i \rVert_2^2},
        \qquad z = 10 x,

    with four foxholes: the domain center, the upper corner and two
    alternating corners.

    ===  =============================  ======
    i    center :math:`a_i`             c_i
    ===  =============================  ======
    1    :math:`(5, 5, 5, \dots)`        0.25
    2    :math:`(10, 10, 10, \dots)`     0.5
    3    :math:`(1, 9, 1, 9, \dots)`     0.75
    4    :math:`(9, 1, 9, 1, \dots)`     1
    ===  =============================  ======

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Each coordinate is mapped from :math:`[0, 1]` onto :math:`[0, 10]`.

    This is built on the foxhole form of the Shekel function, a sum of
    :math:`1 / (c_i + \lVert z - a_i \rVert^2)` terms, with the sign flipped
    so that the foxholes are maxima rather than minima. It does **not**
    reproduce the standard 4-D Shekel parameters: those use 10 foxholes with
    different centers and weights, apply only in 4-D, and negate the sum,
    giving a minimum of about :math:`-10.5364` at :math:`(4, 4, 4, 4)`.

    The highest peak is at or near the domain center, where
    :math:`f(0.5, \dots, 0.5) \approx 4.081` for :math:`d = 2` (the deepest
    foxhole alone contributes :math:`1 / 0.25 = 4`). These parameters are
    original to flatpy.

    References
    ----------
    - J. Shekel, "Test functions for multimodal search techniques", *Fifth
      Annual Princeton Conference on Information Sciences and Systems*, 1971.
    - VLSE, Shekel function, https://www.sfu.ca/~ssurjano/shekel.html
    """
    x = 10 * np.atleast_2d(x)
    d = x.shape[1]

    m = 4
    a = np.zeros((m, d))
    c = np.ones(m)

    # i = 0 (center of domain)
    # i = 1 (upper corner)
    # i = 2 (odd low, even high)
    # i = 3 (odd high, even low)
    c[0] = 0.25
    c[1] = 0.5
    c[2] = 0.75
    c[3] = 1
    for j in range(d):
        a[0, j] = 5
        a[1, j] = 10
        if j % 2:
            a[2, j] = 9
            a[3, j] = 1
        else:
            a[2, j] = 1
            a[3, j] = 9

    summand = 0
    for i in range(m):
        subSummand = c[i]
        for j in range(d):
            subSummand += (x[:, j] - a[i, j]) ** 2
        summand += (subSummand) ** -1
    return summand


def shekel(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Deprecated alias of :func:`modified_shekel`.

    Parameters
    ----------
    x : array_like
        Points in :math:`[0, 1]^d`, shape ``(n, d)`` or ``(d,)``.

    Returns
    -------
    numpy.ndarray
        The same values as :func:`modified_shekel`.

    Warns
    -----
    DeprecationWarning
        Always. This is not the standard Shekel function; use
        :func:`modified_shekel` instead.
    """
    warnings.warn(
        "flatpy.nD.shekel is deprecated because it is not the standard Shekel "
        "function; use flatpy.nD.modified_shekel instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return modified_shekel(x)


available_functions = {
    "ackley": ackley,
    "checkerBoard": checkerBoard,
    "diagonal": diagonal,
    "flatTop": flatTop,
    "modified_shekel": modified_shekel,
    "rosenbrock": rosenbrock,
    "salomon": salomon,
    "schwefel": schwefel,
    "shekel": shekel,
}
