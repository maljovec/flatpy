"""Scalar test functions of two variables.

Every function takes points in the unit square :math:`[0, 1]^2`, one point per
row, and returns one value per point. Only the first two coordinates of each
point are used. Functions with a published reference domain map the unit
square onto that domain before evaluating, as each docstring describes.
"""

import math

import numpy as np
import numpy.typing as npt
import scipy.special

from flatpy.utils import unpack_2d


def gerber(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Four additively separable Gaussian ridges with unequal heights.

    .. math::

        f(x, y) = \tfrac{1}{2} e^{-(x - 0.25)^2 / 0.09}
                + \tfrac{3}{4} e^{-(y - 0.25)^2 / 0.09}
                + \tfrac{3}{4} e^{-(x - 0.75)^2 / 0.01}
                + e^{-(y - 0.75)^2 / 0.01}.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    The ridges cross to form four maxima near :math:`(0.25, 0.25)`,
    :math:`(0.25, 0.75)`, :math:`(0.75, 0.25)` and :math:`(0.75, 0.75)`; the
    highest is near :math:`(0.75, 0.75)`.

    This is a modified version of the "fourpeaks" function of Gerber et al.,
    shown in Fig. 2 of their 2010 paper and defined in their ``msr`` R
    package. The centers and widths match ``msr``, but ``msr`` weights all
    four terms by :math:`\tfrac{1}{2}`, while flatpy uses
    :math:`\tfrac{1}{2}, \tfrac{3}{4}, \tfrac{3}{4}, 1` so that the four
    maxima have distinct heights.

    References
    ----------
    - S. Gerber, P.-T. Bremer, V. Pascucci and R. Whitaker, "Visual
      exploration of high dimensional scalar functions", *IEEE Transactions
      on Visualization and Computer Graphics* 16(6):1271--1280, 2010,
      doi:10.1109/TVCG.2010.213.
    - S. Gerber and K. Potter, "Data analysis with the Morse-Smale complex:
      the msr package for R", *Journal of Statistical Software* 50(2), 2012.
    """
    x, y = unpack_2d(_x)
    return (
        (2.0 / 4.0) * np.exp(-((x - 0.25) ** 2) / 0.09)
        + (3.0 / 4.0) * np.exp(-((y - 0.25) ** 2) / 0.09)
        + (3.0 / 4.0) * np.exp(-((x - 0.75) ** 2) / 0.01)
        + (4.0 / 4.0) * np.exp(-((y - 0.75) ** 2) / 0.01)
    )


def gerber_rotated(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r""":func:`gerber` evaluated in a shifted and rotated frame.

    .. math::

        f(u, v) = \mathrm{gerber}(x, y), \qquad
        \begin{pmatrix} x \\ y \end{pmatrix} =
        \begin{pmatrix} \cos\theta & -\sin\theta \\
                        \sin\theta & \cos\theta \end{pmatrix}
        \begin{pmatrix} u \\ v - 0.4 \end{pmatrix},
        \qquad \theta = \pi / 6.

    Parameters
    ----------
    _x : array_like
        Points :math:`(u, v)` in :math:`[0, 1]^2`, shape ``(n, 2)`` or
        ``(2,)``.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    The rotation makes the ridges oblique to the axes, and parts of them fall
    outside the unit square. Original to flatpy (a variant of :func:`gerber`).
    """
    theta = math.pi / 6.0
    u, v = unpack_2d(_x)
    u = u + 0.0
    v = v - 0.4
    x = u * math.cos(theta) - v * math.sin(theta)
    y = u * math.sin(theta) + v * math.cos(theta)
    return (
        (2.0 / 4.0) * np.exp(-((x - 0.25) ** 2) / 0.09)
        + (3.0 / 4.0) * np.exp(-((y - 0.25) ** 2) / 0.09)
        + (3.0 / 4.0) * np.exp(-((x - 0.75) ** 2) / 0.01)
        + (4.0 / 4.0) * np.exp(-((y - 0.75) ** 2) / 0.01)
    )


def local_bumps(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    amplitude: float = 1.0 / 4.0,
    cx: float = 0.5,
    cy: float = 0.5,
) -> npt.NDArray[np.float64]:
    r"""Four narrow Gaussian bumps at the corners of a square around a center.

    .. math::

        f(x, y) = A \sum_{s_x, s_y \in \{-1, 1\}}
                  \exp\left(-\frac{(x - c_x - 0.1 s_x)^2
                                  + (y - c_y - 0.1 s_y)^2}{0.001}\right).

    Parameters
    ----------
    x, y : numpy.ndarray
        The coordinates of the points, as separate arrays of equal shape. No
        rescaling is applied.
    amplitude : float
        The height :math:`A` of each bump.
    cx, cy : float
        The center :math:`(c_x, c_y)`; the bumps sit at
        :math:`(c_x \pm 0.1, c_y \pm 0.1)`.

    Returns
    -------
    numpy.ndarray
        One value per point, with the shape of ``x``.

    Notes
    -----
    Each bump peaks at about :math:`A` (the other three contribute less than
    :math:`10^{-8} A`). Original to flatpy; used by :func:`gerber_bumpy`.
    """
    nx_off = cx - 0.1
    px_off = cx + 0.1
    ny_off = cy - 0.1
    py_off = cy + 0.1

    return (
        amplitude * np.exp(-((x - nx_off) ** 2 + (y - ny_off) ** 2) / 0.001)
        + amplitude * np.exp(-((x - px_off) ** 2 + (y - py_off) ** 2) / 0.001)
        + amplitude * np.exp(-((x - px_off) ** 2 + (y - ny_off) ** 2) / 0.001)
        + amplitude * np.exp(-((x - nx_off) ** 2 + (y - py_off) ** 2) / 0.001)
    )


def gerber_bumpy(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r""":func:`gerber` plus extra bumps around its lowest peak.

    .. math::

        f(x, y) = \mathrm{gerber}(x, y)
                + \tfrac{1}{4} e^{-((x - 0.25)^2 + (y - 0.25)^2) / 0.09}
                + \mathrm{local\_bumps}(x, y, A = \tfrac{1}{8},
                                        c_x = 0.25, c_y = 0.25).

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Adds a broad hill and four small bumps at :math:`(0.15, 0.15)`,
    :math:`(0.15, 0.35)`, :math:`(0.35, 0.15)` and :math:`(0.35, 0.35)` around
    the peak of :func:`gerber` near :math:`(0.25, 0.25)`. The highest peak is
    still near :math:`(0.75, 0.75)`. Original to flatpy (a variant of
    :func:`gerber`).
    """
    x, y = unpack_2d(_x)
    return (
        gerber(_x)
        + (1 / 4.0) * np.exp(-((x - 0.25) ** 2 + (y - 0.25) ** 2) / 0.09)
        + local_bumps(x, y, amplitude=1.0 / 8.0, cx=0.25, cy=0.25)
    )


def gerber_smeared(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r""":func:`gerber` without its broad ridge in :math:`y`.

    .. math::

        f(x, y) = \tfrac{1}{2} e^{-(x - 0.25)^2 / 0.09}
                + \tfrac{3}{4} e^{-(x - 0.75)^2 / 0.01}
                + e^{-(y - 0.75)^2 / 0.01}.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Dropping the :math:`(y - 0.25)` term turns the two maxima of
    :func:`gerber` near :math:`y = 0.25` into ridges along :math:`y`, so the
    function is constant in :math:`y` away from :math:`y = 0.75`. The highest
    peak is near
    :math:`(0.75, 0.75)`. Original to flatpy (a variant of :func:`gerber`).
    """
    x, y = unpack_2d(_x)
    return (
        (1.0 / 2.0) * np.exp(-((x - 0.25) ** 2) / 0.09)
        + (3.0 / 4.0) * np.exp(-((x - 0.75) ** 2) / 0.01)
        + (1.0 / 1.0) * np.exp(-((y - 0.75) ** 2) / 0.01)
    )


def goldstein_price(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Goldstein-Price function on its reference domain.

    .. math::

        f(a, b) = \left[1 + (a + b + 1)^2
                  (19 - 14a + 3a^2 - 14b + 6ab + 3b^2)\right]
                  \left[30 + (2a - 3b)^2
                  (18 - 32a + 12a^2 + 48b - 36ab + 27b^2)\right],

    with :math:`a = 4x - 2` and :math:`b = 4y - 2`.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Each coordinate is mapped from :math:`[0, 1]` onto the reference domain
    :math:`[-2, 2]`, so this matches the reference exactly.

    Global minimum :math:`f = 3` at :math:`(x, y) = (0.5, 0.25)`, the image of
    :math:`(a, b) = (0, -1)`.

    References
    ----------
    - VLSE, Goldstein-Price function, https://www.sfu.ca/~ssurjano/goldpr.html
    - A. A. Goldstein and J. F. Price, "On descent from local minima",
      *Mathematics of Computation* 25(115):569--574, 1971.
    """
    x, y = unpack_2d(_x)
    xa = 4 * x - 2
    ya = 4 * y - 2

    term1 = 1 + (xa + ya + 1) ** 2 * (
        19 - 14 * xa + 3 * (xa**2) - 14 * ya + 6 * xa * ya + 3 * (ya**2)
    )
    term2 = 30 + (2 * xa - 3 * ya) ** 2 * (
        18 - 32 * xa + 12 * (xa**2) + 48 * ya - 36 * xa * ya + 27 * (ya**2)
    )

    return term1 * term2


def hill(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""A single Gaussian hill on a slight tilt.

    .. math::

        f(x, y) = e^{-((x - 0.55)^2 + (y - 0.75)^2) / 0.125} + 0.01 (x + y).

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    The tilt moves the maximum slightly off the hill's center, to about
    :math:`(0.550625, 0.750625)`, where :math:`f \approx 1.01301`. Original to
    flatpy.
    """
    x, y = unpack_2d(_x)
    return np.exp(-((x - 0.55) ** 2 + (y - 0.75) ** 2) / 0.125) + 0.01 * (x + y)


def hill_sided(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""A wide and a narrow hill, blended left to right.

    .. math::

        f(x, y) = \alpha\, h_1 + (1 - \alpha)\, h_2, \qquad
        \alpha = \frac{1}{1 + e^{-20 (x - 0.5)}},

    .. math::

        h_1 = 3 e^{-r^2 / 1.25} + 0.01 (x + y), \qquad
        h_2 = e^{-r^2 / 0.05} + 0.01 (x + y), \qquad
        r^2 = (x - 0.5)^2 + (y - 0.5)^2.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Both hills are centered on :math:`(0.5, 0.5)`; the logistic weight
    :math:`\alpha` selects the wide, tall hill :math:`h_1` on the right
    (:math:`x > 0.5`) and the narrow, short hill :math:`h_2` on the left. At
    the center :math:`f = 2.01`. Original to flatpy.
    """
    x, y = unpack_2d(_x)
    center_x = 0.5
    center_y = 0.5
    sigma_1 = 1.25
    sigma_2 = 0.05
    amplitude_1 = 3.0
    amplitude_2 = 1.0
    eps = 0.01
    blend_rate = 20

    delta_x = x - center_x
    delta_y = y - center_y
    alpha_x = scipy.special.expit(blend_rate * delta_x)
    # alpha_y = scipy.special.expit(blend_rate*delta_y)

    common_numerator = delta_x**2 + delta_y**2
    offset = eps * (x + y)
    h1 = amplitude_1 * np.exp(-common_numerator / sigma_1) + offset
    h2 = amplitude_2 * np.exp(-common_numerator / sigma_2) + offset
    # h3 = alpha_y*h1 + (1 - alpha_y)*h2
    # return alpha_x*h1 + (1. - alpha_x)*h3
    return alpha_x * h1 + (1.0 - alpha_x) * h2


def himmelblau(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Himmelblau's function, rescaled to the unit square.

    .. math::

        f(a, b) = (a^2 + b - 11)^2 + (a + b^2 - 7)^2,
        \qquad a = 12x - 6, \quad b = 12y - 6.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Each coordinate is mapped from :math:`[0, 1]` onto :math:`[-6, 6]`. This is
    a rescaling: the reference domain is :math:`[-5, 5]^2`. Otherwise the
    formula matches the reference.

    Four global minima :math:`f = 0`, at :math:`(a, b) = (3, 2)`,
    :math:`(-2.805118, 3.131312)`, :math:`(-3.779310, -3.283186)` and
    :math:`(3.584428, -1.848126)`; in flatpy's coordinates
    :math:`(x, y) = ((a + 6) / 12, (b + 6) / 12)`.

    References
    ----------
    - M. Jamil and X.-S. Yang, "A literature survey of benchmark functions
      for global optimization problems", 2013, arXiv:1308.4008, function 65.
    - D. M. Himmelblau, *Applied Nonlinear Programming*, McGraw-Hill, 1972.
    """
    x, y = unpack_2d(_x)
    x = 12 * x - 6
    y = 12 * y - 6

    return (x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2


def hinge(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""A V-shaped crease along a vertical line.

    .. math::

        f(x, y) = |x - 0.55|.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied; :math:`y` is ignored.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Minimum :math:`f = 0` along the line :math:`x = 0.55`; maximum
    :math:`f = 0.55` along :math:`x = 0`. Original to flatpy.
    """
    x, _ = unpack_2d(_x)
    # x = math.pi/4.*(x)
    # y = math.pi/4.*(y)
    # return np.cos(2*x) - np.cos(y)
    return np.abs(x - 0.55)


def ranjan(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Second-order polynomial from Ranjan, Bingham and Michailidis (2008).

    .. math::

        f(x, y) = x + y + x y.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. This is the
        reference domain, so no rescaling is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Example 1 of the reference, where the contour of interest is
    :math:`S(1.5) = \{(x, y) : f(x, y) = 1.5\}`, the curve
    :math:`y = (1.5 - x) / (1 + x)`. Matches the reference exactly.

    Increasing in both coordinates: minimum :math:`f = 0` at :math:`(0, 0)`
    and maximum :math:`f = 3` at :math:`(1, 1)`.

    References
    ----------
    - P. Ranjan, D. Bingham and G. Michailidis, "Sequential experiment design
      for contour estimation from complex computer codes", *Technometrics*
      50(4):527--541, 2008, doi:10.1198/004017008000000541.
    """
    x, y = unpack_2d(_x)
    return x + y + x * y


def ridge(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Three Gaussian bumps and an oblique valley on a slight tilt.

    .. math::

        f(x, y) = 0.01 y + \tfrac{1}{2} \left[
            e^{-(x - 0.75)^2 / 0.01}
            + e^{-(x^2 + (y - 1)^2) / 0.1}
            + e^{-(x^2 + y^2) / 0.005}
            - e^{-q(x - 0.25,\, y - 0.25)} \right],

    with :math:`q(u, v) = a u^2 + 2 b u v + c v^2` and, for
    :math:`\theta = \pi / 3`, :math:`\sigma_x = 0.05`, :math:`\sigma_y = 0.04`,

    .. math::

        a = \frac{\cos^2\theta}{2\sigma_x^2} + \frac{\sin^2\theta}{2\sigma_y^2},
        \quad
        b = \frac{\sin 2\theta}{4\sigma_x^2} + \frac{\sin 2\theta}{4\sigma_y^2},
        \quad
        c = \frac{\sin^2\theta}{2\sigma_x^2} + \frac{\cos^2\theta}{2\sigma_y^2}.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    The first term is a ridge along :math:`x = 0.75`; the last is an
    elliptical valley whose global minimum is near :math:`(0.2504, 0.2495)`,
    where :math:`f \approx -0.49654`.

    The usual rotated-Gaussian form has
    :math:`b = -\sin 2\theta / (4\sigma_x^2) + \sin 2\theta / (4\sigma_y^2)`;
    here both terms of :math:`b` are positive, so the valley is not a
    Gaussian with widths :math:`\sigma_x, \sigma_y` rotated by :math:`\theta`.
    The formula above is what is implemented. Original to flatpy.
    """
    x, y = unpack_2d(_x)
    theta = math.pi / 3.0
    sigx = 0.05
    sigy = 0.04
    a = np.cos(theta) ** 2 / (2 * sigx**2) + np.sin(theta) ** 2 / (2 * sigy**2)
    b = np.sin(2 * theta) / (4 * sigx**2) + np.sin(2 * theta) / (4 * sigy**2)
    c = np.sin(theta) ** 2 / (2 * sigx**2) + np.cos(theta) ** 2 / (2 * sigy**2)

    return 0.01 * y + 0.5 * (
        np.exp(-((x - 0.75) ** 2) / 0.01)
        + np.exp(-((x) ** 2 + (y - 1) ** 2) / 0.1)
        + np.exp(-((x) ** 2 + (y) ** 2) / 0.005)
        - np.exp(
            -(
                a * (x - 0.25) ** 2
                + 2 * b * (x - 0.25) * (y - 0.25)
                + c * (y - 0.25) ** 2
            )
        )
    )


def ridge_rounded(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""A variant of :func:`ridge` with a rounded ridge and moved features.

    .. math::

        f(x, y) = 0.01 y + \tfrac{1}{2} \left[
            e^{-(x - 0.75)^2 / 0.01 - (y - 0.5)^2 / 0.4}
            + e^{-((x - 0.1)^2 + (y - 1)^2) / 0.1}
            + e^{-((x - 0.1)^2 + (y - 0.1)^2) / 0.005}
            - e^{-q(x - 0.3,\, y - 0.25)} \right],

    with :math:`q` and its coefficients :math:`a, b, c` as in :func:`ridge`.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    The ridge along :math:`x = 0.75` now fades away from :math:`y = 0.5`, and
    the bumps and valley move inward. The global minimum is near
    :math:`(0.3005, 0.2494)`, where :math:`f \approx -0.49630`. It shares the
    sign of :math:`b` noted in :func:`ridge`. Original to flatpy.
    """
    x, y = unpack_2d(_x)
    theta = math.pi / 3.0
    sigx = 0.05
    sigy = 0.04
    a = np.cos(theta) ** 2 / (2 * sigx**2) + np.sin(theta) ** 2 / (2 * sigy**2)
    b = np.sin(2 * theta) / (4 * sigx**2) + np.sin(2 * theta) / (4 * sigy**2)
    c = np.sin(theta) ** 2 / (2 * sigx**2) + np.cos(theta) ** 2 / (2 * sigy**2)

    return 0.01 * y + 0.5 * (
        np.exp(-(((x - 0.75) ** 2) / 0.01 + ((y - 0.5) ** 2) / 0.4))
        + np.exp(-((x - 0.1) ** 2 + (y - 1) ** 2) / 0.1)
        + np.exp(-((x - 0.1) ** 2 + (y - 0.1) ** 2) / 0.005)
        - np.exp(
            -(a * (x - 0.3) ** 2 + 2 * b * (x - 0.3) * (y - 0.25) + c * (y - 0.25) ** 2)
        )
    )


def strangulation(_x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""A central hill pinched by four narrow pits.

    .. math::

        f(x, y) = e^{-((x - 0.5)^2 + (y - 0.5)^2) / 0.125}
                - 0.2 \sum_{p, q \in \{0.25, 0.75\}}
                  e^{-((x - p)^2 + (y - q)^2) / 0.001}.

    Parameters
    ----------
    _x : array_like
        Points in :math:`[0, 1]^2`, shape ``(n, 2)`` or ``(2,)``. No rescaling
        is applied.

    Returns
    -------
    numpy.ndarray
        One value per point, shape ``(n,)``.

    Notes
    -----
    Maximum :math:`f \approx 1` at :math:`(0.5, 0.5)` (the pits reduce it by
    less than :math:`10^{-50}`). The four pits at :math:`(0.25, 0.25)`,
    :math:`(0.25, 0.75)`, :math:`(0.75, 0.25)` and :math:`(0.75, 0.75)` are
    equally deep. Original to flatpy.
    """
    x, y = unpack_2d(_x)
    eps = 0.001
    return (
        0
        - (0.2) * np.exp(-(np.power(x - 0.25, 2) + np.power(y - 0.25, 2)) / eps)
        - (0.2) * np.exp(-(np.power(x - 0.25, 2) + np.power(y - 0.75, 2)) / eps)
        - (0.2) * np.exp(-(np.power(x - 0.75, 2) + np.power(y - 0.25, 2)) / eps)
        - (0.2) * np.exp(-(np.power(x - 0.75, 2) + np.power(y - 0.75, 2)) / eps)
        + (1.0) * np.exp(-(np.power(x - 0.50, 2) + np.power(y - 0.50, 2)) / 0.125)
    )


available_functions = {
    "gerber": gerber,
    "gerber_rotated": gerber_rotated,
    "gerber_bumpy": gerber_bumpy,
    "gerber_smeared": gerber_smeared,
    "goldstein_price": goldstein_price,
    "hill": hill,
    "hill_sided": hill_sided,
    "himmelblau": himmelblau,
    "hinge": hinge,
    "ranjan": ranjan,
    "ridge": ridge,
    "ridge_rounded": ridge_rounded,
    "strangulation": strangulation,
}
