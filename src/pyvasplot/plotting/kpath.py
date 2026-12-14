from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray

from pyvasplot.plotting._labels import k_component_label
from pyvasplot.pyvasp import PyVASP


def plot_kpath(
    dft: PyVASP,
    ax: Axes | None = None,
    k_limit: float | None = 3.0,
    path_kwargs: dict | None = None,
    **kwargs,
) -> Axes:
    """Plot the k-point path in reciprocal space.

    Parameters
    ----------
    dft
        Loaded PyVASP calculation.
    ax
        Matplotlib axes. If None, new axes are created.
    k_limit
        Symmetric axis limit in reciprocal-space units. If None or
        nonpositive, it is determined automatically from the plotted points.
    path_kwargs
        Additional arguments passed to ``ax.plot`` for the k-path line.
    **kwargs
        Additional arguments passed to ``ax.scatter``. The default marker
        size is 3 and the default color is red; these can be overridden.
    """
    kpts = np.asarray(dft.kpoints.kpts)

    reciprocal_lattice = dft.structure.lattice.reciprocal_lattice.matrix
    kpts_cart = np.dot(kpts, reciprocal_lattice)

    plot_limit = k_limit
    if plot_limit is None or plot_limit <= 0:
        plot_limit = float(np.max(np.abs(kpts_cart[:, :2]), initial=0.0))

    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 3.5))

    if path_kwargs is None:
        path_kwargs = {"color": "blue"}

    reciprocal_x, reciprocal_y = _reciprocal_lattice_points(
        reciprocal_lattice,
        plot_limit,
    )

    ax.plot(kpts_cart[:, 0], kpts_cart[:, 1], **path_kwargs)

    kwargs.setdefault("s", 3)
    if "color" not in kwargs and "c" not in kwargs:
        kwargs["color"] = "r"
    ax.scatter(reciprocal_x, reciprocal_y, **kwargs)

    if k_limit is not None and k_limit > 0:
        ax.set_xlim(-k_limit, k_limit)
        ax.set_ylim(-k_limit, k_limit)

    ax.set_aspect("equal", "box")
    ax.set_xlabel(k_component_label("x", normalized=False))
    ax.set_ylabel(k_component_label("y", normalized=False))

    return ax


def generate_labels(
    dft: PyVASP,
    kx: NDArray,
) -> tuple[list[float], list[str]]:
    """Generate x-axis positions and labels for a k-path plot."""
    num_kpts = dft.num_kpts

    x_labels_pos = list(np.append(kx[::num_kpts], kx[-1]))

    kpoint_labels = dft.kpoints.labels
    if kpoint_labels is None:
        return x_labels_pos, []

    labels = list(kpoint_labels)
    labels = [labels[0]] + labels[1::2]
    labels = _convert_to_tex(labels)

    return x_labels_pos, labels


def _convert_to_tex(labels: list[str]) -> list[str]:
    """Convert special k-point labels to matplotlib-friendly labels."""
    tex_labels = {
        "Gamma": r"$\Gamma$",
        "\\Gamma": r"$\Gamma$",
    }

    return [tex_labels.get(label, label) for label in labels]


def _reciprocal_lattice_points(
    reciprocal_lattice: NDArray,
    k_limit: float,
) -> tuple[NDArray, NDArray]:
    """Generate reciprocal lattice points within a square plot limit."""
    projected_lattice = reciprocal_lattice[:2, :2]
    inverse_lattice = np.linalg.inv(projected_lattice)
    index_limit = int(
        np.ceil(k_limit * np.max(np.sum(np.abs(inverse_lattice), axis=0)))
    )

    indices = np.arange(-index_limit, index_limit + 1)
    i, j = np.meshgrid(indices, indices, indexing="ij")
    points = np.column_stack((i.ravel(), j.ravel())) @ projected_lattice
    in_view = np.all(np.abs(points) <= k_limit, axis=1)

    return points[in_view, 0], points[in_view, 1]
