"""PROCAR projection plots (band map, scatter map, kx-ky map).

All plots call the ``generate_*`` functions in ``pyvasplot.analysis.projections``;
call those directly if you need the arrays instead of a figure.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from pyvasplot.analysis.projections import (
    generate_procar_band_map,
    generate_procar_kxky_map,
)
from pyvasplot.plotting._labels import (
    ENERGY_LABEL,
    ENERGY_UNIT,
    K_LABEL,
    K_UNIT,
    format_axis_label,
    k_component_label,
)
from pyvasplot.pyvasp import PyVASP

# Coarse grid for the scatter plot, so the dots stay readable.
SCATTER_N_ENERGY_POINTS = 64
SCATTER_N_K_POINTS = 100


def plot_procar_band_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
    k_mirror: bool = False,
    energy_min: float = -3.0,
    energy_max: float = 1.0,
    energy_broadening: float = 0.04,
    k_resolution: float = 0.01,
    cmap: str = "inferno",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Plot an ARPES-like E(k) map of the PROCAR projection.

    ``energy_broadening`` (eV) is the Lorentzian half-width in energy and
    ``k_resolution`` the Gaussian sigma along k. Extra ``kwargs`` go to
    ``pcolormesh`` (e.g. ``vmax``).
    """
    intensity, k, energy = generate_procar_band_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
        k_mirror=k_mirror,
        energy_min=energy_min,
        energy_max=energy_max,
        energy_broadening=energy_broadening,
        k_resolution=k_resolution,
    )

    if ax is None:
        _, ax = plt.subplots()

    kwargs.setdefault("vmin", 0.0)
    ax.pcolormesh(k, energy, intensity.T, cmap=cmap, shading="auto", **kwargs)
    ax.set_xlabel(format_axis_label(K_LABEL, K_UNIT if k_norm is None else None))
    ax.set_ylabel(format_axis_label(ENERGY_LABEL, ENERGY_UNIT))
    return ax


def plot_procar_scatter(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_mirror: bool = False,
    k_flip: bool = False,
    energy_min: float = -3.0,
    energy_max: float = 1.0,
    energy_broadening: float = 0.04,
    k_resolution: float = 0.01,
    min_intensity: float = 0.01,
    size_scale: float = 500.0,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Scatter-style ARPES map: one dot per (k, E) grid point.

    The dot area is ``(intensity - min_intensity) * size_scale``; points below
    ``min_intensity`` are not drawn. The grid is deliberately coarse
    (``SCATTER_N_ENERGY_POINTS`` x ``SCATTER_N_K_POINTS``) so the dots stay readable. Extra
    ``kwargs`` go to ``scatter``.
    """
    intensity, k, energy = generate_procar_band_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
        k_mirror=k_mirror,
        energy_min=energy_min,
        energy_max=energy_max,
        energy_broadening=energy_broadening,
        k_resolution=k_resolution,
        n_energy_points=SCATTER_N_ENERGY_POINTS,
        n_k_points=SCATTER_N_K_POINTS,
    )

    k_mat, energy_mat = np.meshgrid(k, energy)
    sizes = np.clip((intensity.T - min_intensity) * size_scale, 0.0, None)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    visible = sizes > 0
    ax.scatter(k_mat[visible], energy_mat[visible], s=sizes[visible], **kwargs)
    ax.set_xlabel(format_axis_label(K_LABEL, K_UNIT if k_norm is None else None))
    ax.set_ylabel(format_axis_label(ENERGY_LABEL, ENERGY_UNIT))
    return ax


def plot_procar_kxky_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    kx_norm: float | None = None,
    ky_norm: float | None = None,
    kx_mirror: bool = False,
    ky_mirror: bool = False,
    energy_cut: float = 0.0,
    energy_broadening: float = 0.04,
    k_resolution: float = 0.01,
    cmap: str = "inferno",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Constant-energy kx-ky map of the PROCAR projection at ``energy_cut`` (eV).

    Uses the same spectral-function kernel as ``plot_procar_band_map``, so
    use the same ``energy_broadening`` and ``k_resolution`` in both for
    consistent maps. ``kx_mirror`` / ``ky_mirror`` mirror across the zero
    axes. Extra ``kwargs`` go to ``pcolormesh``.
    """
    intensity, kx, ky = generate_procar_kxky_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        kx_norm=kx_norm,
        ky_norm=ky_norm,
        energy_cut=energy_cut,
        energy_broadening=energy_broadening,
        k_resolution=k_resolution,
        kx_mirror=kx_mirror,
        ky_mirror=ky_mirror,
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    kwargs.setdefault("vmin", 0.0)
    ax.pcolormesh(
        kx,
        ky,
        intensity.T,
        cmap=cmap,
        shading="nearest",
        **kwargs,
    )
    ax.set_aspect("auto")
    ax.set_xlabel(k_component_label("x", normalized=kx_norm is not None))
    ax.set_ylabel(k_component_label("y", normalized=ky_norm is not None))
    return ax