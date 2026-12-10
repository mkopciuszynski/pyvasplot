import warnings
from pathlib import Path

import dill

from pyvasplot.data import VASPData
from pyvasplot.io.bs import load_bs
from pyvasplot.io.hse import load_hse
from pyvasplot.io.kxky import load_kxky
from pyvasplot.io.source import DataSource
from pyvasplot.types import CalculationType


class _InvalidCacheFormatError(TypeError):
    pass


def load(
    path: str | Path,
    calculation_type: CalculationType,
    cache_path: Path,
    sub_path: str | Path | None = None,
    reload: bool = False,
    show_progress: bool = False,
    ignore_outcar: bool = False,
) -> VASPData:
    """Load data, optionally skipping OUTCAR on fresh loads; cache hits are unchanged."""

    if not reload and cache_path.exists():
        try:
            return _load_cache(cache_path)
        except _InvalidCacheFormatError as exc:
            warnings.warn(
                f"{exc} Rebuilding the cache from the source data.",
                stacklevel=2,
            )

    with DataSource(path, subpath=sub_path) as calculation_path:
        data = _load_calculation(
            calculation_path,
            calculation_type,
            show_progress=show_progress,
            ignore_outcar=ignore_outcar,
        )

    _save_cache(cache_path, data)

    return data


def _load_calculation(
    path: Path,
    calculation_type: CalculationType,
    show_progress: bool = False,
    ignore_outcar: bool = False,
) -> VASPData:
    """Load a calculation using the appropriate loader."""

    if calculation_type.is_kxky:
        return load_kxky(
            path,
            show_progress=show_progress,
            ignore_outcar=ignore_outcar,
        )

    if calculation_type.is_hse:
        return load_hse(path, calculation_type, ignore_outcar=ignore_outcar)

    return load_bs(path, calculation_type, ignore_outcar=ignore_outcar)


def _load_cache(cache_path: Path) -> VASPData:
    """Load VASP data from a local cache file."""

    with cache_path.open("rb") as file:
        data = dill.load(file)

    if not isinstance(data, VASPData):
        actual_type = f"{type(data).__module__}.{type(data).__qualname__}"
        raise _InvalidCacheFormatError(
            f"Invalid cache format in {cache_path}: "
            f"expected {VASPData.__module__}.{VASPData.__qualname__}, "
            f"got {actual_type}"
        )

    return data


def _save_cache(
    cache_path: Path,
    data: VASPData,
) -> None:
    """Save VASP data to a local cache file."""

    with cache_path.open("wb") as file:
        dill.dump(data, file)
