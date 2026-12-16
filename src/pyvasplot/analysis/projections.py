"""ARPES-like spectral maps from PROCAR projections (``pyvasplot.analysis.projections``).

Physics
-------
DFT gives the band energies E_n(k) and projection weights w_n(k) only at a few
k-points, but both are continuous functions of k. The spectral function is

    A(k, E) = sum_n  w_n(k) * L(E - E_n(k)),     L(x) = 1 / (1 + (x / Gamma)^2)

with Gamma = ``energy_broadening`` (Lorentzian half-width, lifetime-like).

Algorithm (shared by the E(k) map and the kx-ky map)
----------------------------------------------------
1. Keep only the bands that come within ``ENERGY_WINDOW`` (at least ten
   broadenings) of the plotted energies; the Lorentzian tails of all other
   bands are negligible.
2. Interpolate E_n(k) (PCHIP, no overshoot) and w_n(k) (linear, never negative)
   onto a fine k grid.  Bands are interpolated *before* any intensity exists,
   so steep bands stay continuous instead of turning into dotted stripes.
3. Evaluate A on that grid:
     * E(k) map : A(k, E) for a whole energy axis;
     * kx-ky map: A(kx, ky, E_cut) at one energy (a constant-energy cut).
4. Optionally mirror the map across k = 0 (before blurring, so the blur is
   exact across the symmetry axis).
5. Blur along k with a Gaussian of width ``k_resolution`` (analyzer angular
   resolution).

Because both maps use the same kernel and the same ``energy_broadening`` and
``k_resolution``, the E(k) map is a cut of the same A(kx, ky, E) that the
kx-ky map slices at ``energy_cut``.

Each ``compute_*`` function works on plain arrays (easy to test); each
``generate_*`` function pulls the arrays out of a ``PyVASP`` object first.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.ndimage import gaussian_filter1d

from pyvasplot.analysis.bands import generate_line_bands
from pyvasplot.analysis.kpath import generate_kpath_bands
from pyvasplot.pyvasp import PyVASP

__all__ = [
    "ENERGY_WINDOW",
    "N_ENERGY_POINTS",
    "N_K_POINTS",
    "BandMap",
    "KxKyMap",
    "compute_band_map",
    "compute_kxky_map",
    "generate_procar_band_map",
    "generate_procar_bands",
    "generate_procar_kxky_map",
    "mirror_kxky_map",
    "prepare_projection_data",
    "project_procar",
]


# Grid sizes (tuned once, rarely worth changing). The energy step should stay
# below ~1/4 of the energy broadening; the k step below ~|dE/dk|^-1 * broadening.
N_ENERGY_POINTS = 500  # E(k) map: points on the energy axis
N_K_POINTS = 400  # points on every fine k axis (k, kx, ky), before mirroring

# Bands that never come within this distance of the plotted energies are
# ignored (eV). The effective window is at least 10 * energy_broadening, where
# a Lorentzian is down to ~1 % of its peak.
ENERGY_WINDOW = 0.5


class BandMap(NamedTuple):
    """E(k) map. ``intensity[k_index, energy_index]``; unpack as a tuple."""

    intensity: NDArray
    k: NDArray
    energy: NDArray


class KxKyMap(NamedTuple):
    """Constant-energy map. ``intensity[kx_index, ky_index]``; unpack as a tuple."""

    intensity: NDArray
    kx: NDArray
    ky: NDArray


# =========================================================== PROCAR data access
def _orbital_indices_for(
    orbitals: Sequence[str],
    selection: str | Sequence[str] | None,
) -> tuple[int, ...]:
    """Convert selected orbital names into PROCAR orbital indices."""
    if selection is None:
        return tuple(range(len(orbitals)))

    selected = [selection] if isinstance(selection, str) else list(selection)
    if not selected:
        return tuple(range(len(orbitals)))

    return tuple(orbitals.index(orbital) for orbital in selected)


def prepare_projection_data(
    dft: PyVASP,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return ``(k, bands, procar_data)`` for projection calculations."""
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


# ================================================================== helpers
def _make_fine_k_grid(k: NDArray, n_points: int) -> NDArray:
    """Uniform grid with ``n_points`` points from ``k[0]`` to ``k[-1]``."""
    if (
        isinstance(n_points, bool)
        or not isinstance(n_points, (int, np.integer))
        or n_points < 2
    ):
        raise ValueError("The number of k points must be an integer of at least 2.")
    return np.linspace(k[0], k[-1], n_points)


def _selection_half_window(energy_broadening: float) -> float:
    """Distance (eV) beyond the plotted energies within which bands are kept."""
    return max(ENERGY_WINDOW, 10 * energy_broadening)


def _select_bands_in_energy_range(
    band_energies: NDArray,
    weights: NDArray,
    energy_low: float,
    energy_high: float,
) -> tuple[NDArray, NDArray]:
    """Keep only bands whose energy range overlaps ``[energy_low, energy_high]``.

    The bands are on the last axis of both arrays; the range of a band is taken
    over all k points. This is exact for the later PCHIP interpolation: PCHIP
    is monotonic between samples, so an interpolated band never leaves the
    range of its sampled values. A band outside the window at every sample
    therefore cannot enter it in between.
    """
    k_axes = tuple(range(band_energies.ndim - 1))
    lowest = band_energies.min(axis=k_axes)
    highest = band_energies.max(axis=k_axes)
    keep = (highest >= energy_low) & (lowest <= energy_high)
    return band_energies[..., keep], weights[..., keep]


def _interpolate_band_energies(
    k: NDArray,
    band_energies: NDArray,
    k_fine: NDArray,
    axis: int = 0,
) -> NDArray:
    """Interpolate band energies along ``axis`` with PCHIP (smooth, no overshoot)."""
    return PchipInterpolator(k, band_energies, axis=axis)(k_fine)


def _interpolate_band_weights(
    k: NDArray,
    weights: NDArray,
    k_fine: NDArray,
    axis: int = 0,
) -> NDArray:
    """Linearly interpolate weights along ``axis``; result is clipped to >= 0."""
    return np.clip(interp1d(k, weights, axis=axis)(k_fine), 0.0, None)


def _broaden_bands_in_energy(
    band_energies: NDArray,
    weights: NDArray,
    energy_axis: NDArray,
    energy_broadening: float,
) -> NDArray:
    """Sum weighted Lorentzians over bands; return ``[k_index, energy_index]``.

    For each band, calculate
    ``weight * 1 / (1 + ((energy - band_energy) / energy_broadening) ** 2)``
    across the k and energy axes, then add it to the result. A reusable scratch
    array and in-place operations avoid temporary arrays; Lorentzian tails are
    not truncated.
    """
    intensity = np.zeros((band_energies.shape[0], len(energy_axis)))
    scratch = np.empty_like(intensity)
    for band in range(band_energies.shape[1]):
        np.subtract(
            energy_axis[np.newaxis, :],
            band_energies[:, band, np.newaxis],
            out=scratch,
        )
        np.divide(scratch, energy_broadening, out=scratch)
        np.square(scratch, out=scratch)
        scratch += 1.0
        np.reciprocal(scratch, out=scratch)
        scratch *= weights[:, band, np.newaxis]
        intensity += scratch
    return intensity


def _broaden_bands_at_energy(
    band_energies: NDArray,
    weights: NDArray,
    energy: float,
    energy_broadening: float,
) -> NDArray:
    """Sum weighted Lorentzians at one energy over the last (band) axis.

    Reuse a scratch array for the Lorentzian calculation to avoid intermediate
    arrays; the full Lorentzian tails are retained.
    """
    scratch = np.empty_like(band_energies, dtype=float)
    np.subtract(energy, band_energies, out=scratch)
    np.divide(scratch, energy_broadening, out=scratch)
    np.square(scratch, out=scratch)
    scratch += 1.0
    np.reciprocal(scratch, out=scratch)
    scratch *= weights
    return np.sum(scratch, axis=-1)


def mirror_around_zero(intensity: NDArray, k: NDArray) -> tuple[NDArray, NDArray]:
    """Mirror a map (k along axis 0) that starts at k = 0 to negative k."""
    if not np.isclose(k[0], 0.0):
        raise ValueError("k_mirror requires the k axis to start at 0.")
    return (
        np.concatenate((intensity[:0:-1], intensity), axis=0),
        np.concatenate((-k[:0:-1], k)),
    )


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
            (np.flip(map_mirrored[1:, :], axis=0), map_mirrored),
            axis=0,
        )
        kx_mirrored = np.concatenate((-kx[:0:-1], kx))

    if ky_mirror:
        map_mirrored = np.concatenate(
            (np.flip(map_mirrored[:, 1:], axis=1), map_mirrored),
            axis=1,
        )
        ky_mirrored = np.concatenate((-ky[:0:-1], ky))

    return map_mirrored, kx_mirrored, ky_mirrored


def _blur_along_k(
    intensity: NDArray,
    k: NDArray,
    k_resolution: float,
    axis: int = 0,
) -> NDArray:
    """Gaussian blur along ``axis``; ``k_resolution`` is sigma in k units."""
    if k_resolution <= 0:
        return intensity
    k_step = k[1] - k[0]
    return gaussian_filter1d(
        intensity, sigma=k_resolution / k_step, axis=axis, mode="nearest"
    )


def _check_common_parameters(energy_broadening: float, k_resolution: float) -> None:
    if not np.isfinite(energy_broadening) or energy_broadening <= 0:
        raise ValueError("energy_broadening must be greater than zero.")
    if not np.isfinite(k_resolution) or k_resolution < 0:
        raise ValueError("k_resolution must be zero or greater.")


# ====================================================== E(k) map: array level
def compute_band_map(
    k: NDArray,
    band_energies: NDArray,
    weights: NDArray,
    energy_min: float = -3.0,
    energy_max: float = 1.0,
    n_energy_points: int = N_ENERGY_POINTS,
    energy_broadening: float = 0.04,
    k_resolution: float = 0.01,
    n_k_points: int = N_K_POINTS,
    k_mirror: bool = False,
) -> BandMap:
    """Compute an ARPES-like E(k) intensity map from arrays only.

    Bands that never come within ``ENERGY_WINDOW`` (at least ten broadenings)
    of ``[energy_min, energy_max]`` are ignored before interpolation.

    Parameters
    ----------
    k : (nk,) strictly increasing k coordinates.
    band_energies : (nk, nbands) energies, already relative to the Fermi level.
    weights : (nk, nbands) projection weight of each band.
    energy_min, energy_max : energy window of the map (eV).
    n_energy_points : points on the energy axis. Keep the step
        ``(energy_max - energy_min) / (n_energy_points - 1)`` below about a
        quarter of ``energy_broadening``.
    energy_broadening : Lorentzian half-width in energy (eV), lifetime-like.
    k_resolution : Gaussian sigma along k (k units), analyzer-like resolution.
        Use 0 for no blur.
    n_k_points : points on the fine k axis, before mirroring. Increase it if
        steep bands look dotted; the spacing should satisfy
        ``|dE/dk| * dk < energy_broadening``.
    k_mirror : mirror the map to negative k (k must start at 0).
    """
    k = np.asarray(k, dtype=float)
    band_energies = np.asarray(band_energies, dtype=float)
    weights = np.asarray(weights, dtype=float)

    _check_common_parameters(energy_broadening, k_resolution)
    if (
        isinstance(n_energy_points, bool)
        or not isinstance(n_energy_points, (int, np.integer))
        or n_energy_points < 2
    ):
        raise ValueError("n_energy_points must be an integer of at least 2.")
    if k.ndim != 1 or len(k) < 2:
        raise ValueError("k must be a one-dimensional array with at least two points.")
    if (
        band_energies.ndim != 2
        or band_energies.shape != weights.shape
        or band_energies.shape[0] != len(k)
    ):
        raise ValueError("band_energies and weights must be (nk, nbands).")
    if not np.all(np.diff(k) > 0):
        raise ValueError(
            "k must be strictly increasing (compute path segments separately)."
        )

    half_window = _selection_half_window(energy_broadening)
    band_energies, weights = _select_bands_in_energy_range(
        band_energies,
        weights,
        energy_min - half_window,
        energy_max + half_window,
    )

    k_fine = _make_fine_k_grid(k, n_k_points)
    energy_axis = np.linspace(energy_min, energy_max, n_energy_points)

    if band_energies.shape[1] == 0:  # no band near the window: empty map
        intensity = np.zeros((len(k_fine), n_energy_points))
    else:
        energies_fine = _interpolate_band_energies(k, band_energies, k_fine)
        weights_fine = _interpolate_band_weights(k, weights, k_fine)
        intensity = _broaden_bands_in_energy(
            energies_fine, weights_fine, energy_axis, energy_broadening
        )

    if k_mirror:  # before the blur, so the blur is exact across k = 0
        intensity, k_fine = mirror_around_zero(intensity, k_fine)

    intensity = _blur_along_k(intensity, k_fine, k_resolution)
    return BandMap(intensity, k_fine, energy_axis)


# ===================================================== kx-ky map: array level
def compute_kxky_map(
    kx: NDArray,
    ky: NDArray,
    band_energies: NDArray,
    weights: NDArray,
    energy_cut: float = 0.0,
    energy_broadening: float = 0.04,
    k_resolution: float = 0.01,
    n_kx_points: int = N_K_POINTS,
    n_ky_points: int = N_K_POINTS,
    kx_mirror: bool = True,
    ky_mirror: bool = True,
) -> KxKyMap:
    """Compute a constant-energy map A(kx, ky, E_cut) from arrays only.

    Same kernel as ``compute_band_map``, evaluated at the single energy
    ``energy_cut`` on a 2D k grid. Bands that never come within
    ``ENERGY_WINDOW`` (at least ten broadenings) of ``energy_cut`` are ignored
    before interpolation.

    Parameters
    ----------
    kx, ky : strictly increasing coordinates; both start at 0 if mirrored.
    band_energies : (nkx, nky, nbands) energies relative to the Fermi level.
    weights : (nkx, nky, nbands) projection weights.
    energy_cut : energy of the constant-energy cut (eV).
    energy_broadening, k_resolution : see ``compute_band_map``.
    n_kx_points, n_ky_points : fine-grid points per axis, before mirroring.
    kx_mirror, ky_mirror : mirror across the kx = 0 / ky = 0 axes.
    """
    kx = np.asarray(kx, dtype=float)
    ky = np.asarray(ky, dtype=float)
    band_energies = np.asarray(band_energies, dtype=float)
    weights = np.asarray(weights, dtype=float)

    _check_common_parameters(energy_broadening, k_resolution)
    if kx.ndim != 1 or len(kx) < 2 or ky.ndim != 1 or len(ky) < 2:
        raise ValueError(
            "kx and ky must be one-dimensional arrays with at least two points."
        )
    if band_energies.ndim != 3 or band_energies.shape[:2] != (len(kx), len(ky)):
        raise ValueError("band_energies must have shape (nkx, nky, nbands).")
    if weights.shape != band_energies.shape:
        raise ValueError("weights must have the same shape as band_energies.")
    if not np.all(np.diff(kx) > 0) or not np.all(np.diff(ky) > 0):
        raise ValueError("kx and ky must be strictly increasing.")

    kx_fine = _make_fine_k_grid(kx, n_kx_points)
    ky_fine = _make_fine_k_grid(ky, n_ky_points)

    half_window = _selection_half_window(energy_broadening)
    band_energies, weights = _select_bands_in_energy_range(
        band_energies,
        weights,
        energy_cut - half_window,
        energy_cut + half_window,
    )

    if band_energies.shape[-1] == 0:  # no band near the cut: empty map
        intensity = np.zeros((len(kx_fine), len(ky_fine)))
    else:
        # Separable interpolation: first along kx (axis 0), then ky (axis 1).
        energies_fine = _interpolate_band_energies(kx, band_energies, kx_fine, axis=0)
        energies_fine = _interpolate_band_energies(ky, energies_fine, ky_fine, axis=1)
        weights_fine = _interpolate_band_weights(kx, weights, kx_fine, axis=0)
        weights_fine = _interpolate_band_weights(ky, weights_fine, ky_fine, axis=1)

        intensity = _broaden_bands_at_energy(
            energies_fine, weights_fine, energy_cut, energy_broadening
        )

    if kx_mirror or ky_mirror:  # before the blur, so it is exact across the axes
        intensity, kx_fine, ky_fine = mirror_kxky_map(
            intensity, kx_fine, ky_fine, kx_mirror=kx_mirror, ky_mirror=ky_mirror
        )

    intensity = _blur_along_k(intensity, kx_fine, k_resolution, axis=0)
    intensity = _blur_along_k(intensity, ky_fine, k_resolution, axis=1)
    return KxKyMap(intensity, kx_fine, ky_fine)


# ================================================== PyVASP-level: E(k) bands
def _generate_procar_band_data(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    ion_reduction: Literal["sum", "mean"] = "mean",
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
) -> tuple[NDArray, NDArray, NDArray]:
    """Prepare k coordinates, shifted band energies, and projected weights."""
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
        ion_reduction,
    )
    return kx, bands - dft.energy_reference, projection


def generate_procar_bands(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return k coordinates, Fermi-shifted band energies, and PROCAR weights."""
    return _generate_procar_band_data(
        dft,
        ions=ions,
        orbitals=orbitals,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )


def generate_procar_band_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    ion_reduction: Literal["sum", "mean"] = "mean",
    k_section: int | None = None,
    k_norm: float | None = None,
    k_flip: bool = False,
    k_mirror: bool = False,
    energy_min: float = -3.0,
    energy_max: float = 1.0,
    n_energy_points: int = N_ENERGY_POINTS,
    energy_broadening: float = 0.04,
    k_resolution: float = 0.01,
    n_k_points: int = N_K_POINTS,
) -> BandMap:
    """E(k) map of the PROCAR projection onto selected ions and orbitals.

    Returns ``BandMap(intensity, k, energy)`` with
    ``intensity[k_index, energy_index]``. See ``compute_band_map`` for the
    meaning of the broadening and resolution parameters.
    """
    k, energies, weights = _generate_procar_band_data(
        dft,
        ions=ions,
        orbitals=orbitals,
        ion_reduction=ion_reduction,
        k_section=k_section,
        k_norm=k_norm,
        k_flip=k_flip,
    )
    return compute_band_map(
        k,
        energies,
        weights,
        energy_min=energy_min,
        energy_max=energy_max,
        n_energy_points=n_energy_points,
        energy_broadening=energy_broadening,
        k_resolution=k_resolution,
        n_k_points=n_k_points,
        k_mirror=k_mirror,
    )


# ================================================== PyVASP-level: kx-ky map
def _collect_kxky_slices(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None,
    orbitals: str | Sequence[str] | None,
    ion_reduction: Literal["sum", "mean"],
    kx_norm: float | None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Loop over the ky slices; return ``kx, bands, weights`` as (nkx, nky, nb)."""
    original_ky = dft.selected_ky
    band_slices: list[NDArray] = []
    weight_slices: list[NDArray] = []
    kx_reference: NDArray | None = None

    try:
        for ky_index in range(dft.nky):
            dft.selected_ky = ky_index
            kx, bands, procar_data = prepare_projection_data(dft, k_norm=kx_norm)

            if kx_reference is None:
                kx_reference = kx
            elif kx.shape != kx_reference.shape or not np.allclose(kx, kx_reference):
                raise ValueError("kx coordinates must be identical across ky slices.")

            band_slices.append(bands - dft.energy_reference)
            weight_slices.append(
                project_procar(
                    procar_data, dft.procar_orbitals, ions, orbitals, ion_reduction
                )
            )
    finally:
        dft.selected_ky = original_ky

    assert kx_reference is not None
    return (
        kx_reference,
        np.stack(band_slices, axis=1),
        np.stack(weight_slices, axis=1),
    )


def generate_procar_kxky_map(
    dft: PyVASP,
    ions: int | Sequence[int] | np.ndarray | None = None,
    orbitals: str | Sequence[str] | None = None,
    ion_reduction: Literal["sum", "mean"] = "mean",
    kx_norm: float | None = None,
    ky_norm: float | None = None,
    energy_cut: float = 0.0,
    energy_broadening: float = 0.04,
    k_resolution: float = 0.01,
    n_kx_points: int = N_K_POINTS,
    n_ky_points: int = N_K_POINTS,
    kx_mirror: bool = True,
    ky_mirror: bool = True,
) -> KxKyMap:
    """Constant-energy kx-ky map of the PROCAR projection.

    Returns ``KxKyMap(intensity, kx, ky)`` with ``intensity[kx_index, ky_index]``
    (usable as an xarray ``DataArray`` with dims ``("kx", "ky")``). The ky
    slices are assumed to be uniformly spaced from 0 to ``ky_norm`` (or
    ``dft.kynorm``). See ``compute_kxky_map`` for the parameters.
    """
    if dft.kxky is None:
        raise RuntimeError("KXKY data has not been loaded.")
    if dft.nky < 2:
        raise ValueError("At least two ky slices are required.")

    kx, bands, weights = _collect_kxky_slices(
        dft, ions, orbitals, ion_reduction, kx_norm
    )
    ky_extent = ky_norm if ky_norm is not None else dft.kynorm
    ky = np.linspace(0.0, ky_extent, dft.nky)

    return compute_kxky_map(
        kx,
        ky,
        bands,
        weights,
        energy_cut=energy_cut,
        energy_broadening=energy_broadening,
        k_resolution=k_resolution,
        n_kx_points=n_kx_points,
        n_ky_points=n_ky_points,
        kx_mirror=kx_mirror,
        ky_mirror=ky_mirror,
    )