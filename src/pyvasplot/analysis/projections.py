from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from pyvasplot.analysis._procar import (
    get_procar_orbitals as _get_procar_orbitals,
)
from pyvasplot.analysis._procar import (
    interpolate_map as _interpolate_map,
)
from pyvasplot.analysis._procar import (
    make_energy_map as _make_energy_map,
)
from pyvasplot.analysis._procar import (
    prepare_projection_data as _prepare_projection_data,
)
from pyvasplot.analysis._procar import (
    project_procar as _project_procar,
)
from pyvasplot.analysis.bands import _shifted_energy
from pyvasplot.pyvasp import PyVASP


def _validate_interpolation_factor(factor: int, name: str) -> None:
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, np.integer))
        or factor < 1
    ):
        raise ValueError(f"{name} must be a positive integer.")


def generate_procar_bands(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate k coordinates, Fermi-shifted band energies, and PROCAR weights."""
    kx, bands, procar_data = _prepare_projection_data(
        dft,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )
    projection = _project_procar(
        procar_data,
        _get_procar_orbitals(dft),
        ions,
        orbitals,
    )
    energy = _shifted_energy(dft, bands)

    return kx, energy, projection


def generate_procar_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
    e_min: float = -3.0,
    e_max: float = 1.0,
    ek_size: int = 256,
    lorentz_width: float = 0.04,
    k_interpolation_factor: int = 2,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate an interpolated spectral map and its k and energy coordinates.

    The returned tuple contains ``(map, kx, energy)``. The map is indexed as
    ``map[kx_index, energy_index]``.

    ``k_interpolation_factor`` is the number of subdivisions per original
    k interval. A value of 1 keeps the original k-point sampling.
    """
    _validate_interpolation_factor(
        k_interpolation_factor,
        "k_interpolation_factor",
    )

    kx, bands, procar_data = _prepare_projection_data(
        dft,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )
    projection = _project_procar(
        procar_data,
        _get_procar_orbitals(dft),
        ions,
        orbitals,
    )
    procar_map = _make_energy_map(
        dft,
        kx,
        bands,
        projection,
        e_min,
        e_max,
        ek_size,
        lorentz_width,
    )
    kx_interp = np.linspace(
        kx.min(),
        kx.max(),
        (len(kx) - 1) * k_interpolation_factor + 1,
    )
    procar_map_interp = _interpolate_map(
        kx,
        procar_map,
        kx_interp,
    )
    energy = np.linspace(e_min, e_max, ek_size)

    return procar_map_interp, kx_interp, energy


def generate_procar_kxky_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    kx_norm: float | None = None,
    ky_norm: float | None = None,
    e_cut: float = 0.0,
    e_cut_width: float = 0.1,
    ek_size: int = 256,
    lorentz_width: float = 0.04,
    kx_interpolation_factor: int = 1,
    ky_interpolation_factor: int = 1,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate a KXKY spectral map and its ``kx`` and ``ky`` coordinates.

    The returned tuple contains ``(map, kx_interp, ky_interp)``. The map is
    indexed as ``map[kx_index, ky_index]``; both coordinate arrays match the
    corresponding map dimensions and can be used to construct an xarray
    ``DataArray`` with dimensions ``("kx", "ky")``.

    ``e_cut_width`` sets the sampled energy range to
    ``e_cut +/- 5 * e_cut_width``. ``ek_size`` is the number of energy samples.
    ``kx_interpolation_factor`` and ``ky_interpolation_factor`` set the number
    of subdivisions per original interval on their respective axes. A value
    of 1 keeps the original sampling on that axis.
    """
    if dft.kxky is None:
        raise RuntimeError("KXKY data has not been loaded.")

    if lorentz_width <= 0:
        raise ValueError("lorentz_width must be greater than zero.")

    if e_cut_width <= 0:
        raise ValueError("e_cut_width must be greater than zero.")

    if ek_size < 2:
        raise ValueError("ek_size must be at least 2.")

    _validate_interpolation_factor(
        kx_interpolation_factor,
        "kx_interpolation_factor",
    )
    _validate_interpolation_factor(
        ky_interpolation_factor,
        "ky_interpolation_factor",
    )

    original_ky = dft.selected_ky
    n_ky = dft.nky

    if n_ky < 2:
        raise ValueError("n_ky must be at least 2.")

    try:
        dft.selected_ky = 0
        kx, _, _ = _prepare_projection_data(
            dft,
            k_norm=kx_norm,
        )
        map_kxky = np.zeros((len(kx), n_ky))
        e_min = e_cut - e_cut_width * 5
        e_max = e_cut + e_cut_width * 5

        for ky in range(n_ky):
            dft.selected_ky = ky
            kx, bands, procar_data = _prepare_projection_data(
                dft,
                k_norm=kx_norm,
            )
            projection = _project_procar(
                procar_data,
                _get_procar_orbitals(dft),
                ions,
                orbitals,
            )
            procar_map = _make_energy_map(
                dft,
                kx,
                bands,
                projection,
                e_min,
                e_max,
                ek_size,
                lorentz_width,
            )

            center = ek_size // 2
            half_width = max(1, int(ek_size * 0.05))
            map_kxky[:, ky] = procar_map[
                :,
                center - half_width : center + half_width,
            ].mean(axis=1)

    finally:
        dft.selected_ky = original_ky

    kx_interp = np.linspace(
        kx.min(),
        kx.max(),
        (len(kx) - 1) * kx_interpolation_factor + 1,
    )
    map_kxky_interp = _interpolate_map(
        kx,
        map_kxky,
        kx_interp,
    )

    ky_extent = ky_norm if ky_norm is not None else dft.kynorm
    ky = np.linspace(0, ky_extent, n_ky)
    ky_interp = ky

    if ky_interpolation_factor > 1:
        if not np.all(np.diff(ky) > 0):
            raise ValueError(
                "ky coordinates must be strictly increasing for ky interpolation."
            )

        ky_interp = np.linspace(
            ky[0],
            ky[-1],
            (n_ky - 1) * ky_interpolation_factor + 1,
        )
        map_kxky_interp = _interpolate_map(
            ky,
            map_kxky_interp.T,
            ky_interp,
        ).T

    return map_kxky_interp, kx_interp, ky_interp
