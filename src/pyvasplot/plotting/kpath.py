from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from pyvasplot.pyvasp import PyVASP


def plot_kpath(
    dft: PyVASP,
    ax: plt.Axes | None = None,
    inv_space_size: int = 3,
    attr: str = "-b",
    axis_limit: float = 2.0,
    **kwargs,
) -> plt.Axes:
    """Plot the k-point path in reciprocal space.

    Parameters
    ----------
    dft
        Loaded PyVASP calculation.
    ax
        Matplotlib axes. If None, new axes are created.
    inv_space_size
        Number of reciprocal lattice translations to display.
    attr
        Matplotlib line style for the k-path.
    axis_limit
        Symmetric axis limit in reciprocal-space units. If None, it is
        determined automatically from the plotted points.
    **kwargs
        Additional arguments passed to ``ax.plot``.
    """
    kpts = np.asarray(dft.kpoints.kpts)

    reciprocal_lattice = dft.structure.lattice.reciprocal_lattice.matrix
    kpts_cart = np.dot(kpts, reciprocal_lattice)

    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))

    reciprocal_x, reciprocal_y = _reciprocal_lattice_points(
        reciprocal_lattice,
        inv_space_size,
    )

    ax.plot(reciprocal_x, reciprocal_y, "ok")
    ax.plot(0, 0, "or")
    ax.plot(kpts_cart[:, 0], kpts_cart[:, 1], attr, **kwargs)

    if axis_limit > 0:
        ax.set_xlim(-axis_limit, axis_limit)
        ax.set_ylim(-axis_limit, axis_limit)

    ax.set_aspect("equal", "box")
    ax.set_xlabel(r"$k_x$ (1/A)")
    ax.set_ylabel(r"$k_y$ (1/A)")

    return ax


def generate_labels(
    dft: PyVASP,
    kx: NDArray,
) -> tuple[list[float], list[str]]:
    """Generate x-axis positions and labels for a k-path plot."""
    num_kpts = dft.num_kpts

    x_labels_pos = list(np.append(kx[::num_kpts], kx[-1]))

    labels = list(dft.kpoints.labels)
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
    inv_space_size: int,
) -> tuple[NDArray, NDArray]:
    """Generate reciprocal lattice translation points."""
    size = inv_space_size * 2 + 1
    x = np.zeros(size**2)
    y = np.zeros(size**2)
    ind = 0

    for i in range(-inv_space_size, inv_space_size + 1):
        for j in range(-inv_space_size, inv_space_size + 1):
            x[ind] = reciprocal_lattice[0, 0] * i + reciprocal_lattice[1, 0] * j
            y[ind] = reciprocal_lattice[0, 1] * i + reciprocal_lattice[1, 1] * j
            ind += 1

    return x, y
