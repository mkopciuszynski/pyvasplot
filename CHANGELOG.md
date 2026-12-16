# Changelog

## v0.6.0

### Added
- Array-level `compute_band_map` and `compute_kxky_map` APIs, returning `BandMap` and `KxKyMap` results.
- `generate_procar_bands` for retrieving selected, Fermi-shifted PROCAR band data.
- Shared spectral-function projection maps with interpolated band energies and weights, Lorentzian energy broadening, and Gaussian k-resolution broadening.
- Plotting functions for band maps, scatter-style projection maps, and constant-energy kx-ky maps.

### Changed
- PROCAR band and kx-ky maps now use the same spectral-function algorithm and support ion reduction by sum or mean.
- kx-ky maps are generated from the full set of ky slices at a requested energy cut, with independent mirroring on each axis.
- KXKY projection maps use coordinate-aware `pcolormesh` rendering to preserve nonuniform kx/ky grid positions.

### Breaking changes
- `generate_procar_map` and `plot_procar_map` are replaced by `generate_procar_band_map` and `plot_procar_band_map`; `plot_procar_bands` is replaced by `plot_procar_scatter`.
- The kx-ky plot is now named `plot_procar_kxky_map`; `generate_procar_kxky_map` now returns a `KxKyMap`.
- `band_e_width` and `band_k_width` are replaced by `energy_broadening` and `k_resolution`. Interpolation-factor options are replaced by analysis grid-point counts; plotting uses fixed grid sizes.

## v0.5.0 - unreleased (alpha)

This is a pre-release; pyvasplot remains in alpha.

### Added
- Public `pyvasplot.analysis` APIs for reusable band, k-path, and PROCAR analysis.
- KXKY loading supports additional PROCAR filename patterns and does not require an OUTCAR; the Fermi level can be set manually.

### Changed
- KXKY maps support separate mirroring and interpolation in both k directions.

### Breaking changes
- `interp_k` was renamed to `k_interpolation_factor`; KXKY maps now use `kx_interpolation_factor` and `ky_interpolation_factor`.
- KXKY map mirroring now uses `kx_mirror` and `ky_mirror` instead of `k_mirror`.
- `plot_kpath` uses `k_limit` instead of `axis_limit`; path styling is now passed with `path_kwargs`.

## v0.4.0

Changelog starts here.