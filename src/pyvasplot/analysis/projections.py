from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from pyvasplot.analysis.bands import (
    generate_line_bands,
)
from pyvasplot.analysis.kpath import generate_kpath_bands
from pyvasplot.pyvasp import PyVASP

__all__ = [
    "generate_procar_band_map",
    "generate_procar_bands",
    "generate_procar_kxky_map",
    "make_energy_map",
    "mirror_kxky_map",
    "prepare_projection_data",
    "project_procar",
]


def _lorentz(
    energy_vec: NDArray,
    energy: float | NDArray,
    width: float,
) -> NDArray:
    """Evaluate a Lorentzian centered at ``energy``."""
    return 1 / (1 + ((energy_vec - energy) / width) ** 2)


def _interpolate_map(
    kx: NDArray,
    data: NDArray,
    kx_interp: NDArray,
) -> NDArray:
    """Interpolate an energy map along the k direction."""
    return CubicSpline(kx, data, axis=0)(kx_interp)


def _orbital_indices_for(
    orbitals: Sequence[str],
    selection: str | Sequence[str] | None,
) -> tuple[int, ...]:
    """Convert selected orbital names into PROCAR orbital indices."""
    if selection is None:
        return tuple(range(len(orbitals)))

    if isinstance(selection, str):
        selected = [selection]
    else:
        selected = list(selection)

    if not selected:
        return tuple(range(len(orbitals)))

    return tuple([orbitals.index(orbital) for orbital in selected])


def _validate_interpolation_factor(factor: int, name: str) -> None:
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, np.integer))
        or factor < 1
    ):
        raise ValueError(f"{name} must be a positive integer.")


def prepare_projection_data(
    dft: PyVASP,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
) -> tuple[NDArray, NDArray, NDArray]:
    """Prepare coordinates, bands, and PROCAR data for projection calculations."""
    if dft.procar is None:
        raise RuntimeError("PROCAR data has not been loaded.")

    if dft.calculation_type is None:
        raise RuntimeError("Calculation type has not been determined.")

    procar_data = dft.procar_data

    if dft.calculation_type.is_path:
        kx, bands = generate_kpath_bands(
            dft,
            k_norm=k_norm,
            k_section=k_section,
        )

        if k_section is not None:
            nk = len(kx)
            start = k_section * nk
            stop = start + nk
            procar_data = procar_data[start:stop, :]
    else:
        kx, bands = generate_line_bands(dft, k_norm)

    if k_flip:
        bands = np.flip(bands, axis=0)
        procar_data = np.flip(procar_data, axis=0)

    return kx, bands, procar_data


def project_procar(
    procar_data: NDArray,
    orbitals: Sequence[str],
    ions: int | Sequence[int] | np.ndarray | None,
    selected_orbitals: str | Sequence[str] | None,
    ion_reduction: Literal["sum", "mean"] = "mean",
) -> NDArray:
    """Sum selected orbitals and reduce selected ions by sum or mean."""
    if ions is None:
        selected_ions = list(range(procar_data.shape[2]))
    elif isinstance(ions, (int, np.integer)):
        selected_ions = [int(ions)]
    else:
        selected_ions = list(ions)
        if not selected_ions:
            selected_ions = list(range(procar_data.shape[2]))

    orbital_indices = _orbital_indices_for(orbitals, selected_orbitals)
    data = np.sum(
        procar_data[:, :, :, orbital_indices],
        axis=3,
    )
    selected_data = data[:, :, selected_ions]

    if ion_reduction == "sum":
        return np.sum(selected_data, axis=2)
    if ion_reduction == "mean":
        return np.mean(selected_data, axis=2)
    raise ValueError("ion_reduction must be 'sum' or 'mean'")

from scipy.interpolate import CubicSpline, interp1d


def make_energy_map(
    dft: PyVASP,
    kx: NDArray,
    bands: NDArray,
    projection: NDArray,
    e_min: float,
    e_max: float,
    e_size: int,
    band_e_width: float,
    kx_out: NDArray | None = None,
) -> NDArray:
    """Convert discrete bands into a Lorentzian-broadened E(k) map.

    Bands are interpolated in k (cubic spline) and projection weights are
    interpolated linearly onto ``kx_out`` *before* the energy broadening is
    applied, so steep bands stay continuous. If ``kx_out`` is None, the
    original ``kx`` grid is used. Returns ``map[k_index, energy_index]``.
    """
    if not np.isfinite(band_e_width) or band_e_width <= 0:
        raise ValueError("band_e_width must be greater than zero.")

    energy_vec = np.linspace(e_min, e_max, e_size)
    shifted_bands = bands - dft.energy_reference

    if kx_out is None:
        bands_k, weights_k = shifted_bands, projection
    else:
        bands_k = CubicSpline(kx, shifted_bands, axis=0)(kx_out)
        weights_k = interp1d(kx, projection, kind="linear", axis=0)(kx_out)

    result = np.zeros((bands_k.shape[0], e_size))
    for ib in range(bands_k.shape[1]):
        result += weights_k[:, ib, np.newaxis] * _lorentz(
            energy_vec[np.newaxis, :],
            bands_k[:, ib, np.newaxis],
            band_e_width,
        )

    return result




def generate_procar_bands(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate k coordinates, Fermi-shifted band energies, and PROCAR weights."""
    kx, bands, procar_data = prepare_projection_data(
        dft,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )
    projection = project_procar(
        procar_data,
        dft.procar_orbitals,
        ions,
        orbitals,
    )
    energy = bands - dft.energy_reference

    return kx, energy, projection


def generate_procar_band_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
    e_min: float = -3.0,
    e_max: float = 1.0,
    ek_size: int = 256,
    band_e_width: float = 0.04,
    k_interpolation_factor: int = 2,
    band_k_width: float = 0.04,
    k_mirror: bool = False,
) -> tuple[NDArray, NDArray, NDArray]:
    """Generate a broadened spectral map and its k and energy coordinates.

    The returned tuple contains ``(map, kx, energy)``. The map is indexed as
    ``map[kx_index, energy_index]``.

    ``band_e_width`` and ``band_k_width`` are Lorentzian half-widths in eV
    and reciprocal-space units, respectively.
    ``k_interpolation_factor`` is the number of subdivisions per original
    k interval. A value of 1 keeps the original k-point sampling.
    """
    _validate_interpolation_factor(
        k_interpolation_factor,
        "k_interpolation_factor",
    )
    if not np.isfinite(band_e_width) or band_e_width <= 0:
        raise ValueError("band_e_width must be greater than zero.")
    if not np.isfinite(band_k_width) or band_k_width <= 0:
        raise ValueError("band_k_width must be greater than zero.")

    kx, bands, procar_data = prepare_projection_data(
        dft,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )
    projection = project_procar(
        procar_data,
        dft.procar_orbitals,
        ions,
        orbitals,
    )
    procar_map = make_energy_map(
        dft,
        kx,
        bands,
        projection,
        e_min,
        e_max,
        ek_size,
        band_e_width,
    )
    kx_interp = np.linspace(
        kx.min(),
        kx.max(),
        (len(kx) - 1) * k_interpolation_factor + 1,
    )
    procar_map = make_energy_map(
        dft,
        kx,
        bands,
        projection,
        e_min,
        e_max,
        ek_size,
        band_e_width,
        kx_out=kx_interp,
    )
    k_broadening = _lorentz(
        kx_interp[:, np.newaxis],
        kx_interp[np.newaxis, :],
        band_k_width,
    )
    k_broadening /= np.sum(k_broadening, axis=1, keepdims=True)
    procar_map_interp = k_broadening @ procar_map

    energy = np.linspace(e_min, e_max, ek_size)

    return procar_map_interp, kx_interp, energy


def mirror_kxky_map(
    map_kxky: NDArray,
    kx: NDArray,
    ky: NDArray,
    kx_mirror: bool = True,
    ky_mirror: bool = True,
) -> tuple[NDArray, NDArray, NDArray]:
    """Mirror a positive-quadrant KXKY map across either or both axes.

    The input map is indexed as ``map[kx_index, ky_index]`` and both
    coordinate arrays must start at zero and increase. The returned map and
    coordinates include each zero axis once.
    """
    map_kxky = np.asarray(map_kxky)
    kx = np.asarray(kx)
    ky = np.asarray(ky)

    if map_kxky.ndim != 2 or kx.ndim != 1 or ky.ndim != 1:
        raise ValueError("map_kxky must be 2D and kx and ky must be 1D.")

    if map_kxky.shape != (len(kx), len(ky)):
        raise ValueError("map_kxky shape must match the kx and ky lengths.")

    if len(kx) < 2 or len(ky) < 2:
        raise ValueError("kx and ky must each contain at least two coordinates.")

    if not np.isclose(kx[0], 0) or not np.isclose(ky[0], 0):
        raise ValueError("kx and ky coordinates must start at zero.")

    if not np.all(np.diff(kx) > 0) or not np.all(np.diff(ky) > 0):
        raise ValueError("kx and ky coordinates must be strictly increasing.")

    kx = kx.copy()
    ky = ky.copy()
    kx[0] = 0
    ky[0] = 0

    map_mirrored = map_kxky
    kx_mirrored = kx
    ky_mirrored = ky

    if kx_mirror:
        map_mirrored = np.concatenate(
            (
                np.flip(map_mirrored[1:, :], axis=0),
                map_mirrored,
            ),
            axis=0,
        )
        kx_mirrored = np.concatenate((-kx[:0:-1], kx))

    if ky_mirror:
        map_mirrored = np.concatenate(
            (
                np.flip(map_mirrored[:, 1:], axis=1),
                map_mirrored,
            ),
            axis=1,
        )
        ky_mirrored = np.concatenate((-ky[:0:-1], ky))

    return map_mirrored, kx_mirrored, ky_mirrored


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
    kx_mirror: bool = True,
    ky_mirror: bool = True,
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
    of 1 keeps the original sampling on that axis. ``kx_mirror`` and
    ``ky_mirror`` independently mirror the map across their zero axes; both
    default to ``True``. The sampled map is interpolated separately along
    ``kx`` and ``ky``; this separable interpolation does not inherently favor
    either axis. The input slices must share the same ``kx`` coordinates, and
    their ``ky`` coordinates are assumed to be uniformly spaced from zero to
    ``ky_norm`` (or ``dft.kynorm``).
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
        kx_grid = None
        map_kxky = None
        e_min = e_cut - e_cut_width * 5
        e_max = e_cut + e_cut_width * 5

        for ky in range(n_ky):
            dft.selected_ky = ky
            kx_slice, bands, procar_data = prepare_projection_data(
                dft,
                k_norm=kx_norm,
            )
            if kx_grid is None:
                kx_grid = kx_slice
                map_kxky = np.zeros((len(kx_grid), n_ky))
            elif kx_slice.shape != kx_grid.shape or not np.allclose(
                kx_slice,
                kx_grid,
            ):
                raise ValueError("kx coordinates must be identical across ky slices.")

            projection = project_procar(
                procar_data,
                dft.procar_orbitals,
                ions,
                orbitals,
            )
            procar_map = make_energy_map(
                dft,
                kx_slice,
                bands,
                projection,
                e_min,
                e_max,
                ek_size,
                lorentz_width,
            )

            center = ek_size // 2
            half_width = max(1, int(ek_size * 0.05))
            assert map_kxky is not None
            map_kxky[:, ky] = procar_map[
                :,
                center - half_width : center + half_width,
            ].mean(axis=1)

    finally:
        dft.selected_ky = original_ky

    assert kx_grid is not None and map_kxky is not None

    kx_interp = np.linspace(
        kx_grid.min(),
        kx_grid.max(),
        (len(kx_grid) - 1) * kx_interpolation_factor + 1,
    )
    map_kxky_interp = _interpolate_map(
        kx_grid,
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

    if kx_mirror or ky_mirror:
        map_kxky_interp, kx_interp, ky_interp = mirror_kxky_map(
            map_kxky_interp,
            kx_interp,
            ky_interp,
            kx_mirror=kx_mirror,
            ky_mirror=ky_mirror,
        )

    return map_kxky_interp, kx_interp, ky_interp
