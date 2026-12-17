# Changelog

## v0.6.0

### Added
- Array-level `compute_spectral_map` and `compute_constant_energy_map` APIs, returning `SpectralMap` and `ConstantEnergyMap` results.
- `generate_projected_bands` for retrieving selected, Fermi-shifted band data.
- Shared spectral-function projection maps with interpolated band energies and weights, Lorentzian energy broadening, and Gaussian k-resolution broadening.
- Plotting functions for band maps, scatter-style projection maps, and constant-energy kx-ky maps.

### Changed
- PROCAR band and kx-ky maps now use the same spectral-function algorithm and support ion reduction by sum or mean.
- kx-ky maps are generated from the full set of ky slices at a requested energy cut, with independent mirroring on each axis.
- KXKY projection maps use coordinate-aware `pcolormesh` rendering to preserve nonuniform kx/ky grid positions.

### Breaking changes
- The projection API uses `plot_fat_bands`, `plot_spectral_map`, and `plot_constant_energy_map`.
- Spectral analysis uses `e_broadening` and `k_broadening`; fixed fine-grid constants replace interpolation-factor options.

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