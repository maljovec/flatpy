"""Add a picture of every flatpy test function to its API documentation.

autodoc hands each function's docstring to :func:`add_picture`, which appends a
``plot`` directive (from :mod:`matplotlib.sphinxext.plot_directive`) calling
:func:`draw`. The figures are drawn during the docs build, so they always show
the code as it is; the docstrings themselves stay unchanged.
"""

import importlib
import inspect
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogFormatterMathtext, LogLocator

# One figure per function in these modules; every public function in them is a
# test function.
MODULES = ("flatpy.twoD", "flatpy.nD")

# The n-dimensional functions are drawn in this many dimensions, as the slice
# through the first two coordinates with the others held fixed.
N_DIMS = 3
FIXED = 0.5
# checkerBoard (and flatTop, built on it) is 0/0 on the planes x_i = 0.5.
FIXED_OVERRIDES = {"checkerBoard": 0.25, "flatTop": 0.25}

# Positive functions whose values span several orders of magnitude, so a linear
# color scale would hide everything but the steepest corner.
LOG_SCALE = {"goldstein_price", "rosenbrock"}

RESOLUTION = 200  # an even count, so the grid avoids x = 0.5 itself


def _fixed_value(name):
    return FIXED_OVERRIDES.get(name, FIXED)


def _evaluate(module_name, name):
    """Return the grid axes and the function's values on the slice."""
    func = getattr(importlib.import_module(module_name), name)
    t = np.linspace(0, 1, RESOLUTION)
    x, y = np.meshgrid(t, t)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        # shekel is a deprecated alias of modified_shekel.
        warnings.simplefilter("ignore", DeprecationWarning)
        if "y" in inspect.signature(func).parameters:
            # local_bumps takes its coordinates as separate arrays.
            z = func(x, y)
        else:
            dims = 2 if module_name == "flatpy.twoD" else N_DIMS
            points = np.full((x.size, dims), _fixed_value(name))
            points[:, 0] = x.ravel()
            points[:, 1] = y.ravel()
            z = func(points).reshape(x.shape)
    return x, y, z


def _use_log_scale(name):
    return name in LOG_SCALE


def draw(module_name, name):
    """Draw a filled contour plot of one test function over the unit square."""
    x, y, z = _evaluate(module_name, name)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    if _use_log_scale(name):
        levels = np.geomspace(np.nanmin(z), np.nanmax(z), 30)
        filled = ax.contourf(x, y, z, levels=levels, norm=LogNorm(), cmap="viridis")
        ticks = {"ticks": LogLocator(), "format": LogFormatterMathtext()}
    else:
        filled = ax.contourf(x, y, z, levels=30, cmap="viridis")
        ticks = {}
    ax.contour(x, y, z, levels=filled.levels[::3], colors="k", linewidths=0.4)
    fig.colorbar(filled, ax=ax, **ticks)
    ax.set_aspect("equal")
    if module_name == "flatpy.nD":
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
    else:
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    fig.tight_layout()


def _caption(module_name, name):
    func = getattr(importlib.import_module(module_name), name)
    defaults = any(
        p.default is not p.empty for p in inspect.signature(func).parameters.values()
    )
    label = f"``{name}``" + (", with its default parameters," if defaults else "")
    scale = " Colors use a log scale." if _use_log_scale(name) else ""
    if module_name == "flatpy.twoD":
        return f"{label} over the unit square.{scale}"
    return (
        f"{label} in {N_DIMS} dimensions: the slice through "
        f":math:`x_1` and :math:`x_2` with :math:`x_3 = {_fixed_value(name)}`."
        f"{scale}"
    )


def add_picture(app, what, name, obj, options, lines):
    """Append a plot of the test function to its docstring."""
    if what != "function":
        return
    module_name, _, func_name = name.rpartition(".")
    # autodoc also reads imported members, such as twoD's unpack_2d.
    if module_name not in MODULES or obj.__module__ != module_name:
        return
    lines.extend(
        [
            "",
            ".. plot::",
            f"   :caption: {_caption(module_name, func_name)}",
            "",
            "   from function_pictures import draw",
            f"   draw({module_name!r}, {func_name!r})",
            "",
        ]
    )


def setup(app):
    app.setup_extension("matplotlib.sphinxext.plot_directive")
    app.connect("autodoc-process-docstring", add_picture)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
