import re
import warnings
from pathlib import Path

from pymatgen.core import IStructure
from pymatgen.io.vasp.outputs import Kpoints, Outcar, Procar
from tqdm.auto import tqdm

from pyvasplot.data import KXKYData, KXKYSlice, VASPData


def load_kxky(
    path: Path,
    ignore_outcar: bool = False,
    show_progress: bool = False,
) -> VASPData:
    """Load indexed PROCAR/KPOINTS slices, optionally skipping OUTCAR loading."""

    procar_files = _indexed_files(path, "PROCAR*")
    kpoints_files = _indexed_files(path, "KPOINTS*")
    outcar_files = {} if ignore_outcar else _indexed_files(path, "OUTCAR*")

    if not procar_files:
        raise FileNotFoundError(
            f"No indexed PROCAR files found in KXKY directory: {path}"
        )

    if not kpoints_files:
        raise FileNotFoundError(
            f"No indexed KPOINTS files found in KXKY directory: {path}"
        )

    procar_indices = set(procar_files)
    kpoints_indices = set(kpoints_files)
    if procar_indices != kpoints_indices:
        missing_kpoints = sorted(procar_indices - kpoints_indices)
        missing_procar = sorted(kpoints_indices - procar_indices)
        raise ValueError(
            "KXKY PROCAR/KPOINTS index mismatch: "
            f"missing KPOINTS indices {missing_kpoints}; "
            f"missing PROCAR indices {missing_procar}."
        )

    if outcar_files and set(outcar_files) != procar_indices:
        warnings.warn(
            "Ignoring incomplete or mismatched OUTCAR set in KXKY directory: "
            f"found indices {sorted(outcar_files)}, "
            f"expected {sorted(procar_indices)}.",
            stacklevel=2,
        )
        outcar_files = {}

    slices = []

    for ky, file_index in enumerate(
        tqdm(
            sorted(procar_indices),
            total=len(procar_indices),
            desc="Loading KXKY",
            unit="ky",
            disable=not show_progress,
        )
    ):
        outcar_file = outcar_files.get(file_index)
        slices.append(
            KXKYSlice(
                ky=ky,
                procar=Procar(procar_files[file_index]),
                outcar=Outcar(outcar_file) if outcar_file is not None else None,
                kpoints=Kpoints.from_file(kpoints_files[file_index]),
            )
        )

    structure = IStructure.from_file(path / "CONTCAR")

    return VASPData(
        procar=slices[0].procar,
        kpoints=slices[0].kpoints,
        outcar=None,
        structure=structure,
        kxky=KXKYData(slices=slices),
    )


def _indexed_files(path: Path, pattern: str) -> dict[int, Path]:
    prefix = pattern.removesuffix("*")
    files = {}
    index_pattern = re.compile(rf"{re.escape(prefix)}[._]?(\d+)")

    for file in path.glob(pattern):
        if file.name == prefix:
            continue

        match = index_pattern.fullmatch(file.name)
        if match is None:
            raise ValueError(
                f"Expected indexed files matching {pattern!r}; got {file.name!r}"
            )

        index = int(match.group(1))
        if index in files:
            raise ValueError(
                f"Duplicate index {index} for {prefix}: "
                f"{files[index].name!r} and {file.name!r}"
            )
        files[index] = file

    return files


def _sort_indexed_files(path: Path, pattern: str) -> list[Path]:
    return [file for _, file in sorted(_indexed_files(path, pattern).items())]
