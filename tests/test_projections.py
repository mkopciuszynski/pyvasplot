import tempfile
import unittest
from pathlib import Path
from typing import cast

import numpy as np
from pymatgen.io.vasp.outputs import Outcar, Procar
from pymatgen.util.typing import Spin

from pyvasplot import PyVASP
from pyvasplot.analysis import (
    _orbital_indices_for,
    compute_band_map,
    compute_kxky_map,
    prepare_projection_data,
    project_procar,
)
from pyvasplot.analysis.projections import (
    _broaden_bands_at_energy,
    _broaden_bands_in_energy,
)

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = DATA_DIR / "WSb_110_GGA_0012"

EXPECTED_ORBITALS = ["s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2"]

# Values copied from selected records in the fixture's PROCAR file.
EXPECTED_BAND_ENERGIES = {
    (0, 0): -34.55425867,
    (0, 1): -34.47250960,
    (1, 1): -34.47232214,
    (-1, -2): 6.44046041,
    (-1, -1): 6.46746462,
}

EXPECTED_PROJECTIONS = {
    (0, 0, 0, 0): 0.000,
    (0, 0, 0, 1): 0.013,
    (0, 0, 10, 1): 0.145,
    (-1, -1, 10, 0): 0.172,
    (-1, -1, 11, 0): 0.009,
}


class TestComputeBandMap(unittest.TestCase):
    def test_broadens_each_band_with_its_projection_weight(self):
        band_energies = np.array([[0.0, 0.5], [0.25, -0.5]])
        weights = np.array([[1.0, 0.5], [0.25, 2.0]])
        energy_axis = np.array([-0.5, 0.0, 0.5])
        broadening = 0.2

        expected = np.zeros((2, len(energy_axis)))
        for band in range(band_energies.shape[1]):
            expected += weights[:, band, np.newaxis] / (
                1.0
                + (
                    (
                        energy_axis[np.newaxis, :]
                        - band_energies[:, band, np.newaxis]
                    )
                    / broadening
                )
                ** 2
            )

        actual = _broaden_bands_in_energy(
            band_energies,
            weights,
            energy_axis,
            broadening,
        )

        np.testing.assert_allclose(actual, expected)

    def test_interpolates_bands_before_broadening_and_mirrors_k(self):
        result = compute_band_map(
            k=np.array([0.0, 1.0]),
            band_energies=np.array([[0.0], [1.0]]),
            weights=np.ones((2, 1)),
            energy_min=-1.0,
            energy_max=1.0,
            n_energy_points=3,
            energy_broadening=1.0,
            k_resolution=0.0,
            n_k_points=3,
            k_mirror=True,
        )

        np.testing.assert_allclose(result.k, [-1.0, -0.5, 0.0, 0.5, 1.0])
        self.assertEqual(result.intensity.shape, (5, 3))
        np.testing.assert_allclose(result.intensity[0], result.intensity[-1])
        np.testing.assert_allclose(result.intensity[1], result.intensity[-2])
        np.testing.assert_allclose(result.intensity[2], [0.5, 1.0, 0.5])
        np.testing.assert_allclose(result.energy, [-1.0, 0.0, 1.0])

    def test_clips_interpolated_projection_weights_to_nonnegative(self):
        result = compute_band_map(
            k=np.array([0.0, 1.0]),
            band_energies=np.zeros((2, 1)),
            weights=np.array([[-1.0], [1.0]]),
            energy_min=0.0,
            energy_max=0.0,
            n_energy_points=2,
            energy_broadening=1.0,
            k_resolution=0.0,
            n_k_points=3,
        )

        np.testing.assert_allclose(result.intensity[:, 0], [0.0, 0.0, 1.0])

    def test_rejects_mismatched_shapes_and_nonincreasing_k(self):
        with self.assertRaisesRegex(ValueError, "same shape|\\(nk, nbands\\)"):
            compute_band_map(
                np.array([0.0, 1.0]),
                np.zeros((2, 1)),
                np.zeros((1, 1)),
            )

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            compute_band_map(
                np.array([0.0, 0.0]),
                np.zeros((2, 1)),
                np.ones((2, 1)),
            )

    def test_rejects_invalid_grid_dimensions(self):
        with self.assertRaisesRegex(ValueError, "integer of at least 2"):
            compute_band_map(
                np.array([0.0, 1.0]),
                np.zeros((2, 1)),
                np.ones((2, 1)),
                n_k_points=2.5,
            )

        with self.assertRaisesRegex(ValueError, "one-dimensional array"):
            compute_band_map(
                np.array([[0.0, 1.0]]),
                np.zeros((2, 1)),
                np.ones((2, 1)),
            )


class TestComputeKxKyMap(unittest.TestCase):
    def test_broadens_each_band_at_energy_with_its_projection_weight(self):
        band_energies = np.array(
            [[[0.0, 0.5], [0.25, -0.5]], [[0.1, 0.3], [0.4, -0.2]]]
        )
        weights = np.array(
            [[[1.0, 0.5], [0.25, 2.0]], [[0.6, 1.2], [0.8, 0.3]]]
        )
        energy = 0.0
        broadening = 0.2
        expected = np.sum(
            weights
            / (
                1.0
                + ((energy - band_energies) / broadening) ** 2
            ),
            axis=-1,
        )

        actual = _broaden_bands_at_energy(
            band_energies,
            weights,
            energy,
            broadening,
        )

        np.testing.assert_allclose(actual, expected)

    def test_interpolates_and_mirrors_axes_independently(self):
        energies = np.add.outer([0.0, 1.0], [0.0, 1.0])[:, :, np.newaxis]
        result = compute_kxky_map(
            kx=np.array([0.0, 1.0]),
            ky=np.array([0.0, 1.0]),
            band_energies=energies,
            weights=np.ones_like(energies),
            energy_cut=0.0,
            energy_broadening=1.0,
            k_resolution=0.0,
            n_kx_points=3,
            n_ky_points=3,
            kx_mirror=True,
            ky_mirror=False,
        )

        np.testing.assert_allclose(result.kx, [-1.0, -0.5, 0.0, 0.5, 1.0])
        np.testing.assert_allclose(result.ky, [0.0, 0.5, 1.0])
        self.assertEqual(result.intensity.shape, (5, 3))
        np.testing.assert_allclose(result.intensity[0], result.intensity[-1])
        np.testing.assert_allclose(result.intensity[1], result.intensity[-2])
        np.testing.assert_allclose(result.intensity[2], [1.0, 0.8, 0.5])

    def test_rejects_mismatched_energy_and_weight_shapes(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            compute_kxky_map(
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
                np.zeros((2, 2, 1)),
                np.ones((2, 2, 2)),
            )


class TestProjections(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp_dir.name) / "dft_local"

        self.dft = PyVASP(
            MODEL_DIR,
            sub_path="BS_001",
            calculation_type="BS",
            local_dir=self.cache_dir,
        )
        self.dft.load(reload=True)
        self.procar = cast(Procar, self.dft.procar)
        self.outcar = cast(Outcar, self.dft.outcar)

    def tearDown(self):
        self._tmp_dir.cleanup()

    def test_procar_data(self):
        """Verify loaded metadata and selected values from the PROCAR fixture."""

        dft = self.dft

        self.assertTrue(dft.full_path.is_absolute())

        self.assertEqual(dft.nkpoints, 64)
        self.assertEqual(dft.nbands, 128)
        self.assertEqual(dft.nions, 19)

        efermi = cast(float, self.outcar.efermi)
        self.assertAlmostEqual(efermi, 4.5587, places=4)
        self.assertAlmostEqual(dft.eshift, 0.0)

        procar = self.procar

        self.assertEqual(procar.data[Spin.up].shape, (64, 128, 19, 9))
        self.assertEqual(procar.nbands, 128)
        self.assertEqual(procar.nions, 19)
        self.assertEqual(
            procar.orbitals, ["s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2"]
        )
        self.assertEqual(dft.procar_orbitals, EXPECTED_ORBITALS)
        self.assertEqual(procar.nkpoints, 64)

        eigenvalues = dft.eigenvalues
        self.assertIsNotNone(eigenvalues)
        self.assertEqual(eigenvalues.shape, (64, 128))

        for (kpoint, band), expected in EXPECTED_BAND_ENERGIES.items():
            with self.subTest(kpoint=kpoint, band=band):
                self.assertAlmostEqual(eigenvalues[kpoint, band], expected, places=5)

        procar_data = procar.data[Spin.up]
        for (kpoint, band, ion, orbital), expected in EXPECTED_PROJECTIONS.items():
            with self.subTest(kpoint=kpoint, band=band, ion=ion, orbital=orbital):
                self.assertAlmostEqual(
                    procar_data[kpoint, band, ion, orbital], expected, places=3
                )

    def test_projections(self):
        """Verify orbital selection, ion reduction, and energy preparation."""
        orbitals = cast(list[str], self.procar.orbitals)
        self.assertEqual(orbitals, EXPECTED_ORBITALS)
        self.assertEqual(_orbital_indices_for(orbitals, ("px", "py")), (3, 1))

        kx, bands, procar_data = prepare_projection_data(self.dft)

        projected = project_procar(
            procar_data,
            orbitals,
            ions=0,
            selected_orbitals="s",
        )
        self.assertAlmostEqual(projected[0, 0], 0.000, places=3)
        self.assertAlmostEqual(projected[-1, -1], 0.163, places=3)

        projected = project_procar(
            procar_data,
            orbitals,
            ions=0,
            selected_orbitals=("px", "py"),
        )
        self.assertAlmostEqual(projected[0, 0], 0.013, places=3)
        self.assertAlmostEqual(projected[-1, -1], 0.006, places=3)

        projected = project_procar(
            procar_data,
            orbitals,
            ions=0,
            selected_orbitals=("s", "py"),
        )
        self.assertAlmostEqual(projected[0, 0], 0.013, places=3)
        self.assertAlmostEqual(projected[-1, -1], 0.169, places=3)

        projected = project_procar(
            procar_data,
            orbitals,
            ions=0,
            selected_orbitals=None,
        )
        self.assertAlmostEqual(projected[0, 0], 0.013, places=3)
        self.assertAlmostEqual(projected[-1, -1], 0.180, places=3)

        projected = project_procar(
            procar_data,
            orbitals,
            ions=None,
            selected_orbitals="py",
            ion_reduction="sum",
        )

        self.assertAlmostEqual(projected[0, 0], (0.972), places=2)

        projected = project_procar(
            procar_data,
            orbitals,
            ions=11,
            selected_orbitals="py",
        )

        self.assertAlmostEqual(projected[0, 2], 0.060, places=3)

        self.assertAlmostEqual(bands[0, 0], EXPECTED_BAND_ENERGIES[0, 0], places=5)
        self.assertAlmostEqual(bands[-1, -1], EXPECTED_BAND_ENERGIES[-1, -1], places=5)

        self.assertAlmostEqual(kx[0], 0.0)
        self.assertAlmostEqual(kx[-1], self.dft.knorm)

        self.assertAlmostEqual(
            (bands - self.dft.energy_reference)[0, 0],
            EXPECTED_BAND_ENERGIES[0, 0] - 4.5587,
            places=4,
        )


if __name__ == "__main__":
    unittest.main()
