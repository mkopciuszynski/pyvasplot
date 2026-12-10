from pathlib import Path

from pyvasplot.data import VASPData
from pyvasplot.io.bs import load_bs


def load_hse(
    path: Path,
    calculation_type,
    ignore_outcar: bool = False,
) -> VASPData:

    data = load_bs(
        path,
        calculation_type,
        ignore_outcar=ignore_outcar,
    )

    # HSE-specific processing here

    return data
