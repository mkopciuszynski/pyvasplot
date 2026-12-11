from dataclasses import dataclass

from pymatgen.core.structure import IStructure
from pymatgen.io.vasp import Kpoints
from pymatgen.io.vasp.outputs import Outcar, Procar


@dataclass
class KXKYSlice:
    ky: int
    procar: Procar
    kpoints: Kpoints
    outcar: Outcar | None


@dataclass
class KXKYData:
    slices: list[KXKYSlice]

    @property
    def nky(self) -> int:
        return len(self.slices)


@dataclass
class VASPData:
    """Container for loaded VASP data.

    For KXKY calculations, ``procar`` and ``kpoints`` refer to the first slice.
    """

    procar: Procar
    kpoints: Kpoints
    outcar: Outcar | None
    structure: IStructure | None

    kxky: KXKYData | None = None
