from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from pyvasplot.analysis.projections import (
    generate_procar_bands,
    generate_procar_kxky_map,
    generate_procar_band_map,
)
from pyvasplot.plotting._labels import (
    ENERGY_LABEL,
    K_LABEL,
    k_component_label,
)
from pyvasplot.pyvasp import PyVASP


def plot_procar_bands(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_mirror: bool = False,
    k_flip: bool = False,
    e_min: float = -3.0,
    e_max: float = 1.0,
    min_val: float = 0.01,
    norm_val: float = 0.1,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Plot projected band structure using PROCAR weights."""
    kx, energy, projection = generate_procar_bands(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )

    weight = (projection - min_val) * 1000 * norm_val
    valid = weight > 0

    valid &= energy > e_min
    valid &= energy < e_max

    kx_mat = np.repeat(kx, dft.nbands).reshape(
        len(kx),
        dft.nbands,
    )

    if ax is None:
        _, ax = plt.subplots()

    if k_mirror:
        ax.scatter(
            kx_mat[valid],
            energy[valid],
            s=weight[valid],
            **kwargs,
        )
        ax.scatter(
            -kx_mat[valid],
            energy[valid],
            s=weight[valid],
            **kwargs,
        )
    else:
        ax.scatter(
            kx_mat[valid],
            energy[valid],
            s=weight[valid],
            **kwargs,
        )

    ax.set_xlabel(K_LABEL)
    ax.set_ylabel(ENERGY_LABEL)
    ax.set_ylim(e_min, e_max)

    return ax


def plot_procar_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_mirror: bool = False,
    k_flip: bool = False,
    e_min: float = -3.0,
    e_max: float = 1.0,
    ek_size: int = 256,
    lorentz_width: float = 0.04,
    k_interpolation_factor: int = 2,
    cmap: str = "inferno",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Create an ARPES-like map from PROCAR projections.

    ``k_interpolation_factor`` sets the number of subdivisions per original
    k interval; 1 keeps the original k-point sampling.
    """
    procar_map_interp, kx_interp, _ = generate_procar_band_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
        e_min=e_min,
        e_max=e_max,
        ek_size=ek_size,
        lorentz_width=lorentz_width,
        k_interpolation_factor=k_interpolation_factor,
    )
    k_extent = k_norm if k_norm is not None else float(kx_interp.max())

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    if k_mirror:
        procar_map_interp = np.concatenate(
            (
                np.flip(procar_map_interp, axis=0),
                procar_map_interp,
            ),
            axis=0,
        )

        ax.imshow(
            procar_map_interp.T,
            cmap=cmap,
            aspect="auto",
            origin="lower",
            extent=(-k_extent, k_extent, e_min, e_max),
            **kwargs,
        )
    else:
        ax.imshow(
            procar_map_interp.T,
            cmap=cmap,
            aspect="auto",
            origin="lower",
            extent=(0, k_extent, e_min, e_max),
            **kwargs,
        )

    ax.set_xlabel(K_LABEL)
    ax.set_ylabel(ENERGY_LABEL)

    return ax


def plot_procar_scatter(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_mirror: bool = False,
    k_flip: bool = False,
    e_min: float = -3.0,
    e_max: float = 1.0,
    ek_size: int = 64,
    min_val: float = 0.01,
    norm_val: float = 0.5,
    lorentz_width: float = 0.04,
    k_interpolation_factor: int = 1,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Create a scatter-style ARPES map from PROCAR projections.

    ``k_interpolation_factor`` sets the number of subdivisions per original
    k interval; 1 keeps the original k-point sampling.
    """
    procar_map_interp, kx_interp, energy_vec = generate_procar_band_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
        e_min=e_min,
        e_max=e_max,
        ek_size=ek_size,
        lorentz_width=lorentz_width,
        k_interpolation_factor=k_interpolation_factor,
    )

    k_mat, energy_mat = np.meshgrid(
        kx_interp,
        energy_vec,
    )

    scatter_data = (procar_map_interp - min_val) * 1000 * norm_val

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    ax.scatter(
        k_mat,
        energy_mat,
        s=scatter_data.T,
        **kwargs,
    )

    if k_mirror:
        ax.scatter(
            -k_mat,
            energy_mat,
            s=scatter_data.T,
            **kwargs,
        )

    ax.set_xlabel(K_LABEL)
    ax.set_ylabel(ENERGY_LABEL)

    return ax


def plot_procar_kxky(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    kx_norm: float | None = None,
    ky_norm: float | None = None,
    kx_mirror: bool = False,
    ky_mirror: bool = False,
    e_cut: float = 0.0,
    e_cut_width: float = 0.1,
    ek_size: int = 256,
    lorentz_width: float = 0.04,
    kx_interpolation_factor: int = 1,
    ky_interpolation_factor: int = 1,
    cmap: str = "inferno",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Create a KXKY spectral map from PROCAR projections.

    ``e_cut_width`` sets the sampled energy range to
    ``e_cut +/- 5 * e_cut_width``. ``ek_size`` is the number of energy samples.
    ``kx_interpolation_factor`` and ``ky_interpolation_factor`` set the number
    of subdivisions per original interval on their respective axes. A value
    of 1 keeps the original sampling on that axis.
    ``kx_mirror`` and ``ky_mirror`` independently mirror the map across the
    corresponding zero axis.
    """
    map_kxky_interp, kx_interp, ky_interp = generate_procar_kxky_map(
        dft,
        ions=ions,
        orbitals=orbitals,
        kx_norm=kx_norm,
        ky_norm=ky_norm,
        e_cut=e_cut,
        e_cut_width=e_cut_width,
        ek_size=ek_size,
        lorentz_width=lorentz_width,
        kx_interpolation_factor=kx_interpolation_factor,
        ky_interpolation_factor=ky_interpolation_factor,
        kx_mirror=kx_mirror,
        ky_mirror=ky_mirror,
    )

    kx_extent = kx_norm if kx_norm is not None else float(kx_interp.max())
    ky_extent = ky_norm if ky_norm is not None else dft.kynorm

    if ax is None:
        _, ax = plt.subplots(
            figsize=(6, 4),
        )

    if kx_mirror or ky_mirror:
        kx_step = kx_interp[1] - kx_interp[0]
        ky_step = ky_interp[1] - ky_interp[0]

        ax.imshow(
            map_kxky_interp.T,
            cmap=cmap,
            aspect="auto",
            origin="lower",
            extent=(
                kx_interp[0] - kx_step / 2,
                kx_interp[-1] + kx_step / 2,
                ky_interp[0] - ky_step / 2,
                ky_interp[-1] + ky_step / 2,
            ),
            **kwargs,
        )

    else:
        ax.imshow(
            map_kxky_interp.T,
            cmap=cmap,
            aspect="auto",
            origin="lower",
            extent=(
                0,
                kx_extent,
                0,
                ky_extent,
            ),
            **kwargs,
        )

    ax.set_xlabel(k_component_label("x", normalized=kx_norm is not None))
    ax.set_ylabel(k_component_label("y", normalized=ky_norm is not None))

    return ax
