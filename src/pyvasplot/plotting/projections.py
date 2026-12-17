"""Projection plotting functions."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from pyvasplot._constants import E_MAX, E_MIN
from pyvasplot.analysis.projections import (
    generate_constant_energy_map,
    generate_projected_bands,
    generate_spectral_map,
)
from pyvasplot.plotting._labels import (
    ENERGY_LABEL,
    ENERGY_UNIT,
    K_LABEL,
    K_UNIT,
    format_axis_label,
    generate_labels,
    k_component_label,
)
from pyvasplot.pyvasp import PyVASP

__all__ = [
    "plot_constant_energy_map",
    "plot_fat_bands",
    "plot_spectral_map",
]


def _apply_k_axis(
    dft: PyVASP,
    k: np.ndarray,
    k_norm: float | None,
    k_section: int | None,
    k_start: float,
    k_labels: bool,
    ax: Axes,
) -> None:
    """Set momentum labels and path ticks consistently with ``plot_bands``."""
    ax.set_xlabel(format_axis_label(K_LABEL, K_UNIT if k_norm is None else None))
    if k_labels:
        if dft.calculation_type.is_path:
            label_positions, labels = generate_labels(dft, k)
            if k_section is not None:
                k_labels = False
            if k_labels:
                ax.set_xlim(k_start + k.min(), k_start + k.max())
                if len(label_positions) == len(labels):
                    ax.set_xticks(
                        [k_start + position for position in label_positions],
                        labels,
                    )
        else:
            k_labels = False


def plot_fat_bands(
    dft: PyVASP,
    *,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
    k_mirror: bool = False,
    k_start: float = 0.0,
    k_labels: bool = True,
    e_min: float = E_MIN,
    e_max: float = E_MAX,
    projection_cutoff: float = 0.001,
    marker_scale: float = 5.0,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Plot projected bands as scatter dots.

    Dot area is ``projection * marker_scale`` points squared.
    Points below ``projection_cutoff`` or outside ``[e_min, e_max]`` are omitted.
    Extra ``kwargs`` are passed to ``ax.scatter``.

    Parameters
    ----------
    dft
        Loaded PyVASP calculation.
    ions, orbitals
        Projection selection.
    k_section, k_norm, k_flip
        k-axis selection and normalization.
    k_mirror
        Plot an additional mirrored copy around k = 0.
    k_start
        Starting position of the plotted k-axis.
    k_labels
        Show path k-point labels.
    e_min, e_max
        Fermi-shifted energy window.
    projection_cutoff
        Minimum projection included in the scatter.
    marker_scale
        Scatter area multiplier in points squared.
    ax
        Matplotlib axes.
    """
    k, energy, projection = generate_projected_bands(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )

    visible = (
        (projection >= projection_cutoff)
        & (energy >= e_min)
        & (energy <= e_max)
    )
    plot_k = k_start + k
    plot_energy = energy
    plot_projection = projection
    if k_mirror:
        plot_k = np.concatenate((plot_k, k_start - k), axis=0)
        plot_energy = np.concatenate((plot_energy, plot_energy), axis=0)
        plot_projection = np.concatenate((plot_projection, plot_projection), axis=0)

    k_mesh = np.broadcast_to(plot_k[:, np.newaxis], plot_energy.shape)
    visible_mesh = np.broadcast_to(
        visible if not k_mirror else np.concatenate((visible, visible), axis=0),
        plot_energy.shape,
    )
    selected = visible_mesh

    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 3))

    kwargs.setdefault("facecolors", "none")
    kwargs.setdefault("edgecolors", "white")
    kwargs.setdefault("marker", "o")
    kwargs.setdefault("linewidth", 0.5)

    ax.scatter(
        k_mesh[selected],
        plot_energy[selected],
        s=plot_projection[selected] * marker_scale *  100,
        **kwargs,
    )
    ax.set_xlabel(format_axis_label(K_LABEL, K_UNIT if k_norm is None else None))
    ax.set_ylabel(format_axis_label(ENERGY_LABEL, ENERGY_UNIT))
    ax.set_ylim(e_min, e_max)
    _apply_k_axis(dft, k, k_norm, k_section, k_start, k_labels, ax)
    return ax


def plot_spectral_map(
    dft: PyVASP,
    *,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
    k_mirror: bool = False,
    k_start: float = 0.0,
    k_labels: bool = True,
    e_min: float = E_MIN,
    e_max: float = E_MAX,
    e_broadening: float = 0.04,
    k_broadening: float = 0.01,
    cmap: str = "inferno",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Plot an E(k) spectral-intensity map.

    ``e_broadening`` is the Lorentzian half-width in eV and ``k_broadening``
    is the Gaussian sigma in k units. Extra ``kwargs`` are passed to
    ``ax.pcolormesh``.
    """
    intensity, k, energy = generate_spectral_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
        k_mirror=k_mirror,
        e_min=e_min,
        e_max=e_max,
        e_broadening=e_broadening,
        k_broadening=k_broadening,
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    kwargs.setdefault("vmin", 0.0)
    kwargs.setdefault("rasterized", True)
    ax.pcolormesh(
        k_start + k,
        energy,
        intensity.T,
        cmap=cmap,
        shading="nearest",
        **kwargs,
    )
    ax.set_xlabel(format_axis_label(K_LABEL, K_UNIT if k_norm is None else None))
    ax.set_ylabel(format_axis_label(ENERGY_LABEL, ENERGY_UNIT))
    ax.set_ylim(e_min, e_max)
    _apply_k_axis(dft, k, k_norm, k_section, k_start, k_labels, ax)
    return ax


def plot_constant_energy_map(
    dft: PyVASP,
    *,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    kx_norm: float | None = None,
    ky_norm: float | None = None,
    kx_mirror: bool = False,
    ky_mirror: bool = False,
    e_cut: float = 0.0,
    e_broadening: float = 0.04,
    k_broadening: float = 0.01,
    cmap: str = "inferno",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Plot a kx-ky constant-energy intensity map.

    ``e_broadening`` is the Lorentzian half-width in eV and ``k_broadening``
    is the Gaussian sigma in k units. Extra ``kwargs`` are passed to
    ``ax.pcolormesh``.
    """
    intensity, kx, ky = generate_constant_energy_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        kx_norm=kx_norm,
        ky_norm=ky_norm,
        kx_mirror=kx_mirror,
        ky_mirror=ky_mirror,
        e_cut=e_cut,
        e_broadening=e_broadening,
        k_broadening=k_broadening,
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    kwargs.setdefault("vmin", 0.0)
    ax.pcolormesh(kx, ky, intensity.T, cmap=cmap, shading="nearest", **kwargs)
    ax.set_aspect("auto")
    ax.set_xlabel(k_component_label("x", normalized=kx_norm is not None))
    ax.set_ylabel(k_component_label("y", normalized=ky_norm is not None))
    return ax
