# Changelog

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