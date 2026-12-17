import re
import warnings
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pymatgen.core.structure import IStructure
from pymatgen.electronic_structure.core import Spin
from pymatgen.io.vasp import Kpoints
from pymatgen.io.vasp.outputs import Outcar, Procar

from pyvasplot.data import KXKYData, VASPData
from pyvasplot.types import CalculationType, _infer_calculation_type


class PyVASP:
    def __init__(
        self,
        path: str | Path,
        sub_path: str | None = None,
        calculation_type: CalculationType | str | None = None,
        name: str | None = None,
        local_dir: str | Path = "dft_local",
    ) -> None:
        """Initialize a PyVASP instance.

        Args:
            path: Path to the VASP calculation directory.
            sub_path: Optional subdirectory relative to ``path``.
            calculation_type: VASP calculation type, as a value or enum.
            name: Optional display name for the calculation.
            local_dir: Directory used for local data and cache files.
        """

        self.path = Path(path)
        self.sub_path = sub_path

        self.name = name or _generate_name(str(path), sub_path)

        if calculation_type is None:
            calculation_type = _infer_calculation_type(self.sub_path or self.path)

        try:
            self.calculation_type = CalculationType(calculation_type)
        except (TypeError, ValueError):
            raise ValueError(
                f"Unsupported calculation type: {calculation_type!r}"
            ) from None

        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)

        # private attributes
        self._data: VASPData | None = None
        self._eshift: float = 0.0
        self._efermi: float | None = None
        self._selected_ky: int = 0

    def load(
        self,
        reload: bool = False,
        ignore_outcar: bool = False,
        show_progress: bool = False,
    ) -> None:
        """Load data, optionally skipping OUTCAR on fresh loads; cache hits are unchanged."""

        from pyvasplot.io.loader import load

        self._data = load(
            path=self.path,
            calculation_type=self.calculation_type,
            cache_path=self.cache_path,
            sub_path=self.sub_path,
            reload=reload,
            ignore_outcar=ignore_outcar,
            show_progress=show_progress,
        )

    def __str__(self) -> str:
        lines = [
            f"PyVASP: {self.name}",
            f"  data path: {self.full_data_path}",
            f"  calculation type: {self.calculation_type or '-'}",
            f"  model number: {self.model_number}",
            f"  cache: {self.full_cache_path}",
            f"  e-fermi: {self.efermi} eV",
            f"  eshift: {self.eshift} eV",
        ]

        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"data_path={self.full_data_path!r}, "
            f"calculation_type={self.calculation_type!r}, "
            f"cache_path={self.full_cache_path!r})"
        )

    @property
    def full_path(self) -> Path:
        """Absolute path to the input directory or ZIP archive."""
        return self.path.resolve()

    @property
    def full_data_path(self) -> Path:
        """Absolute path to the calculation, including its subpath."""
        if self.sub_path is None:
            return self.full_path

        return (self.full_path / self.sub_path).resolve()

    @property
    def full_local_dir(self) -> Path:
        """Absolute path to the local cache directory."""
        return self.local_dir.resolve()

    @property
    def cache_path(self) -> Path:
        """Path to the local cache file."""
        return self.local_dir / f"{self.name}.pkl"

    @property
    def full_cache_path(self) -> Path:
        """Absolute path to the local cache file."""
        return self.cache_path.resolve()

    @property
    def eshift(self) -> float:
        return self._eshift

    @eshift.setter
    def eshift(self, value: float) -> None:
        if np.abs(value) > 1.0:
            warnings.warn(
                "The energy shift is bigger than 1 eV!",
                stacklevel=2,
            )
        self._eshift = value

    @property
    def procar(self) -> Procar:
        if self._data is None:
            raise RuntimeError("PROCAR data has not been loaded.")
        if self._data.kxky is not None:
            return self._data.kxky.slices[self._selected_ky].procar
        return self._data.procar

    @property
    def outcar(self) -> Outcar | None:
        """OUTCAR for the current calculation or slice, when available."""
        if self._data is None:
            return None
        if self._data.kxky is not None:
            return self._data.kxky.slices[self._selected_ky].outcar
        return self._data.outcar

    @property
    def kpoints(self) -> Kpoints:
        if self._data is None:
            raise RuntimeError("KPOINTS data has not been loaded.")
        if self._data.kxky is not None:
            return self._data.kxky.slices[self._selected_ky].kpoints
        return self._data.kpoints

    @property
    def kx(self) -> NDArray:
        kx = np.linspace(0.0, self.knorm, self.nkpoints)
        return kx

    @property
    def structure(self) -> IStructure:
        if self._data is None or self._data.structure is None:
            raise RuntimeError("Structure has not been loaded.")
        return self._data.structure

    @property
    def kxky(self) -> KXKYData | None:
        return self._data.kxky if self._data is not None else None

    @property
    def eigenvalues(self):
        return self.procar.eigenvalues[Spin.up]

    @property
    def procar_data(self):
        return self.procar.data[Spin.up]

    @property
    def procar_orbitals(self) -> list[str]:
        orbitals = self.procar.orbitals
        if orbitals is None:
            raise RuntimeError("PROCAR orbital data has not been loaded.")
        return orbitals

    @property
    def efermi(self) -> float | None:
        """Fermi energy, preferring a manually set value over the selected OUTCAR."""
        if self._efermi is not None:
            return self._efermi
        return self.outcar.efermi if self.outcar is not None else None

    @efermi.setter
    def efermi(self, value: float | None) -> None:
        self._efermi = value

    @property
    def energy_reference(self) -> float:
        """Effective Fermi energy, including the user-defined energy shift."""
        if self.efermi is None:
            raise ValueError("Fermi energy was not loaded.")
        return self.efermi + self.eshift

    @property
    def nbands(self) -> int:
        return self.eigenvalues.shape[1]

    @property
    def nkpoints(self) -> int:
        """Number of k-points represented by the parsed electronic data."""
        return self.eigenvalues.shape[0]

    @property
    def nions(self) -> int:
        """Number of ions represented in the loaded projection data."""
        nions = self.procar.nions
        if nions is None:
            raise RuntimeError(
                "Number of ions is unavailable in the loaded PROCAR data."
            )
        return nions

    @property
    def num_kpts(self) -> int:
        """Number of k-points in the current k-path section."""

        return self.kpoints.num_kpts

    @property
    def kpts(self) -> NDArray:
        """K-point coordinates from the KPOINTS file."""
        return np.asarray(self.kpoints.kpts)

    @property
    def cell_real(self) -> NDArray:
        """Real-space lattice vectors."""
        return np.asarray(self.structure.lattice.matrix)

    @property
    def cell_inverse(self) -> NDArray:
        """Reciprocal-space lattice vectors including 2π."""
        return np.asarray(self.structure.lattice.reciprocal_lattice.matrix)

    @property
    def knorm(self) -> float:
        """Total cumulative k-path distance."""

        kpts = self.kpts

        if len(kpts) < 2:
            return 0.0

        kpts_cart = np.dot(kpts, self.cell_inverse)

        distances = np.linalg.norm(
            np.diff(kpts_cart, axis=0),
            axis=1,
        )

        return float(np.sum(distances))

    @property
    def nky(self) -> int:
        """Number of ky slices in KXKY data."""
        if not self.calculation_type.is_kxky:
            raise ValueError("nky is only available for KXKY calculations.")

        if self.kxky is None:
            raise RuntimeError("KXKY data has not been loaded.")

        return self.kxky.nky

    @property
    def selected_ky(self) -> int:
        """Currently selected ky slice."""
        if not self.calculation_type.is_kxky:
            raise ValueError("selected_ky is only available for KXKY calculations.")
        return self._selected_ky

    @selected_ky.setter
    def selected_ky(self, ky: int) -> None:
        """Select a ky slice and expose its data through the main properties."""
        if not self.calculation_type.is_kxky:
            raise ValueError("selected_ky is only available for KXKY calculations.")

        if self.kxky is None:
            raise RuntimeError("KXKY data has not been loaded.")

        if not 0 <= ky < self.kxky.nky:
            raise IndexError(
                f"ky index {ky} is out of range. Valid range is 0-{self.kxky.nky - 1}."
            )

        self._selected_ky = ky

    @property
    def kynorm(self) -> float:
        """Maximum ky coordinate across the KXKY grid."""

        if not self.calculation_type.is_kxky:
            raise ValueError("kynorm is only available for KXKY data.")

        if self.kxky is None:
            raise RuntimeError("KXKY data has not been loaded.")

        ky_values = []

        for slice_data in self.kxky.slices:
            kpts_cart = np.dot(
                slice_data.kpoints.kpts,
                self.cell_inverse,
            )
            ky_values.append(np.max(kpts_cart[:, 1]))

        if not ky_values:
            return 0.0
        return float(np.max(ky_values))

    @property
    def model_number(self) -> str:
        """Return the four-digit model number from the calculation name."""
        match = re.search(r"\d{4}", self.name)

        if match:
            return match.group()

        raise ValueError(f"Could not find a four-digit model number in '{self.name}'.")


def _generate_name(path: str, subpath: str | None = None) -> str:
    normalized = path.replace("\\", "_").replace("/", "_")
    normalized = normalized.replace(":", "_")

    if subpath:
        subpath = subpath.replace("\\", "_").replace("/", "_")
        normalized = f"{normalized}_{subpath}"

    pattern = r"(\d{4})_(.*)"
    match = re.search(pattern, normalized)

    if match:
        return f"{match.group(1)}_{match.group(2)}"

    return normalized
