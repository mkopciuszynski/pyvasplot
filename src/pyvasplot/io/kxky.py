import re
import warnings
from pathlib import Path

from pymatgen.core import IStructure
from pymatgen.io.vasp.outputs import Kpoints, Outcar, Procar
from tqdm.auto import tqdm

from pyvasplot.data import KXKYData, KXKYSlice, VASPData


def load_kxky(path: Path, show_progress: bool = False) -> VASPData:
    """Load a KXKY calculation consisting of indexed VASP files."""

    procar_files = _sort_indexed_files(path, "PROCAR*")
    outcar_files = _sort_indexed_files(path, "OUTCAR*")
    kpoints_files = _sort_indexed_files(path, "KPOINTS*")

    if not procar_files:
        raise FileNotFoundError(
            f"No indexed PROCAR files found in KXKY directory: {path}"
        )

    if not kpoints_files:
        raise FileNotFoundError(
            f"No indexed KPOINTS files found in KXKY directory: {path}"
        )

    if not (len(procar_files) == len(outcar_files) == len(kpoints_files)):
        warnings.warn(
            "KXKY file count mismatch: "
            f"{len(procar_files)} PROCAR files, "
            f"{len(outcar_files)} OUTCAR files, "
            f"{len(kpoints_files)} KPOINTS files.",
            stacklevel=2,
        )

    slices = []

    for ky, (procar_file, kpoints_file) in enumerate(
        tqdm(
            zip(procar_files, kpoints_files),
            total=min(len(procar_files), len(kpoints_files)),
            desc="Loading KXKY",
            unit="ky",
            disable=not show_progress,
        )
    ):
        outcar_file = outcar_files[ky] if ky < len(outcar_files) else None
        slices.append(
            KXKYSlice(
                ky=ky,
                procar=Procar(procar_file),
                outcar=Outcar(outcar_file) if outcar_file is not None else None,
                kpoints=Kpoints.from_file(kpoints_file),
            )
        )

    structure = IStructure.from_file(path / "CONTCAR")

    return VASPData(
        procar=slices[0].procar,
        outcar=slices[0].outcar,
        kpoints=slices[0].kpoints,
        structure=structure,
        kxky=KXKYData(slices=slices),
    )


def _sort_indexed_files(path: Path, pattern: str) -> list[Path]:
    prefix = pattern.removesuffix("*")
    files = [file for file in path.glob(pattern) if file.name != prefix]
    index_pattern = re.compile(rf"{re.escape(prefix)}[._]?(\d+)")

    def get_index(file: Path) -> int:
        match = index_pattern.fullmatch(file.name)
        if match is None:
            raise ValueError(
                f"Expected indexed files matching {pattern!r}; got {file.name!r}"
            )
        return int(match.group(1))

    return sorted(files, key=get_index)
