import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import dill
import numpy as np

from pyvasplot import PyVASP
from pyvasplot.data import VASPData
from pyvasplot.io.loader import _load_cache, _load_calculation, load
from pyvasplot.types import CalculationType

DATA_DIR = Path(__file__).parent / "data"


class TestPyVASP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_data_zip = DATA_DIR / "Sb_111_GGA_0014.zip"
        cls.test_data_dir = DATA_DIR / "Sb_111_GGA_0014"
        cls.test_data_AuSi_zip = DATA_DIR / "AuSi2_hex_GGA_1171.zip"

    def setUp(self):

        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp_dir.name)
        self.cache_dir = self.tmp_dir / "dft_local"

    def tearDown(self):
        self._tmp_dir.cleanup()

    def assert_bs_path_data(self, dft: PyVASP):
        """Check the expected data loaded from the Sb KPATH calculation."""

        procar = dft.procar
        outcar = dft.outcar
        kpoints = dft.kpoints
        structure = dft.structure
        self.assertIsNotNone(procar)
        self.assertIsNotNone(outcar)
        self.assertIsNotNone(kpoints)
        self.assertIsNotNone(structure)

        self.assertIs(dft.procar, procar)
        self.assertIs(dft.outcar, outcar)
        self.assertIs(dft.kpoints, kpoints)
        self.assertIs(dft.structure, structure)

        self.assertEqual(procar.nkpoints, 93)
        self.assertEqual(procar.nbands, 12)
        self.assertEqual(
            procar.orbitals,
            ["s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "x2-y2"],
        )
        np.testing.assert_allclose(
            procar.kpoints[0],
            [0.5, 0.5, 0.0],
        )
        np.testing.assert_allclose(
            procar.kpoints[-1],
            [0.50538, 0.49462, 0.0],
        )

        self.assertEqual(kpoints.num_kpts, 32)
        self.assertEqual(kpoints.labels, ["M", "Gamma", "Gamma", "K", "K", "M"])
        self.assertEqual(structure.composition.reduced_formula, "Sb")
        self.assertEqual(len(structure), 2)

        efermi = dft.efermi
        if efermi is None:
            self.fail("Fermi energy was not loaded")

        self.assertAlmostEqual(efermi, -2.3627, places=3)

        self.assertEqual(dft.nkpoints, 93)
        self.assertEqual(dft.nbands, 12)
        self.assertEqual(dft.nions, 2)

        self.assertEqual(dft.eigenvalues.shape, (93, 12))
        self.assertEqual(dft.procar_data.shape, (93, 12, 2, 9))

        np.testing.assert_allclose(
            dft.eigenvalues[0, :2],
            [-11.81701326, -10.23635854],
        )

        self.assertAlmostEqual(
            dft.eigenvalues[1, 1],
            -10.22156422,
        )

        self.assertAlmostEqual(
            dft.eigenvalues[-1, -1],
            4.76539969,
        )

        self.assertAlmostEqual(
            dft.procar_data[0, 0, 0, 0],
            0.274,
        )

        self.assertAlmostEqual(
            dft.procar_data[1, 1, 0, 3],
            0.021,
        )

        self.assertAlmostEqual(
            dft.procar_data[-1, 11, 0, 3],
            0.014,
        )

    def assert_kxky_data(self, dft: PyVASP):
        """Check the expected data loaded from the AuSi2 KXKY calculation."""

        self.assertEqual(dft.nkpoints, 32)
        self.assertEqual(dft.nbands, 78)
        self.assertEqual(dft.nions, 26)

        self.assertEqual(
            dft.eigenvalues.shape,
            (32, 78),
        )

        self.assertEqual(
            dft.procar_data.shape,
            (32, 78, 26, 9),
        )

        np.testing.assert_allclose(
            dft.eigenvalues[0, 0],
            -13.63450268,
        )

        self.assertAlmostEqual(
            dft.procar_data[0, 0, 4, 0],
            0.017,
        )

        self.assertAlmostEqual(
            dft.procar_data[0, 0, 4, 2],
            0.001,
        )

        self.assertAlmostEqual(
            dft.procar_data[0, 0, 24, 0],
            0.052,
        )

        self.assertAlmostEqual(
            dft.procar_data[0, 0, 25, 6],
            0.006,
        )

    def test_load_kpath(self):
        """Load a KPATH calculation from its concrete directory."""

        dft = PyVASP(
            self.test_data_dir / "BS_MGKM",
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        dft.load(reload=True)

        self.assert_bs_path_data(dft)

    def test_load_kpath_from_zip(self):
        """Load a KPATH calculation from a ZIP archive."""

        dft = PyVASP(
            self.test_data_zip,
            sub_path="BS_MGKM",
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        dft.load(reload=True)

        self.assertEqual(dft.cache_path.parent, self.cache_dir)
        self.assert_bs_path_data(dft)

        outcar_efermi = dft.efermi
        dft.efermi = 1.25
        self.assertEqual(dft.efermi, 1.25)
        dft.efermi = None
        self.assertEqual(dft.efermi, outcar_efermi)

    def test_load_kxky_from_zip(self):
        """Load a KXKY calculation from a ZIP archive."""

        dft = PyVASP(
            self.test_data_AuSi_zip,
            sub_path="BS_BZ",
            calculation_type="KXKY",
            local_dir=self.cache_dir,
        )

        dft.load(reload=True)

        self.assertEqual(dft.cache_path.parent, self.cache_dir)

        self.assertIsNotNone(dft.kxky)

        self.assertGreater(dft.nky, 0)

        self.assertEqual(
            len(dft.kxky.slices),
            dft.nky,
        )

        self.assert_kxky_data(dft)

        cached_dft = PyVASP(
            self.test_data_AuSi_zip,
            sub_path="BS_BZ",
            calculation_type="KXKY",
            local_dir=self.cache_dir,
        )

        with patch(
            "pyvasplot.io.loader.DataSource",
            side_effect=AssertionError("Cache miss: KXKY source was reopened"),
        ):
            cached_dft.load()

        self.assertIsNotNone(cached_dft.kxky)
        self.assertEqual(cached_dft.nky, dft.nky)
        self.assert_kxky_data(cached_dft)

    def test_load_so_static_from_directory(self):
        """Load an SO calculation from its concrete directory."""

        dft = PyVASP(
            self.test_data_dir / "SO_STATIC" / "BS_MGKM",
            calculation_type="SO_STATIC_KPATH",
            local_dir=self.cache_dir,
        )

        dft.load(reload=True)

        self.assertEqual(dft.cache_path.parent, self.cache_dir)
        self.assertIsNotNone(dft.procar)
        self.assertIsNotNone(dft.outcar)
        self.assertIsNotNone(dft.kpoints)
        self.assertIsNotNone(dft.structure)

    def test_load_so_static_from_zip(self):
        """Load an SO calculation nested inside a ZIP archive."""

        dft = PyVASP(
            self.test_data_zip,
            sub_path="SO_STATIC/BS_MGKM",
            calculation_type="SO_STATIC_KPATH",
            local_dir=self.cache_dir,
        )

        dft.load(reload=True)

        self.assertIsNotNone(dft.procar)
        self.assertIsNotNone(dft.outcar)
        self.assertIsNotNone(dft.kpoints)
        self.assertIsNotNone(dft.structure)

    def test_load_from_cache(self):
        """Load the calculation from the local cache."""

        dft = PyVASP(
            self.test_data_zip,
            sub_path="BS_MGKM",
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        dft.load(reload=True)

        self.assertTrue(dft.cache_path.exists())

        cached_dft = PyVASP(
            self.test_data_zip,
            sub_path="BS_MGKM",
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        cached_dft.load()

        self.assert_bs_path_data(cached_dft)

    def test_rebuilds_cache_with_incompatible_data_type(self):
        cache_path = self.tmp_dir / "invalid.pkl"
        with cache_path.open("wb") as file:
            dill.dump("not VASPData", file)

        with (
            patch("pyvasplot.io.loader.DataSource") as data_source,
            patch(
                "pyvasplot.io.loader._load_calculation",
                return_value=VASPData(
                    procar=Mock(),
                    kpoints=Mock(),
                    outcar=None,
                    structure=Mock(),
                ),
            ) as load_calculation,
            self.assertWarnsRegex(UserWarning, "Rebuilding the cache"),
        ):
            data_source.return_value.__enter__.return_value = self.tmp_dir
            data = load(
                path="source",
                calculation_type=CalculationType.BS_KPATH,
                cache_path=cache_path,
            )

        self.assertIsInstance(data, VASPData)
        load_calculation.assert_called_once()
        self.assertIsInstance(_load_cache(cache_path), VASPData)

    def test_load_passes_ignore_outcar_to_fresh_loads(self):
        dft = PyVASP(
            "source",
            calculation_type=CalculationType.BS_KPATH,
            local_dir=self.tmp_dir,
        )

        with (
            patch("pyvasplot.io.loader.DataSource") as data_source,
            patch(
                "pyvasplot.io.loader._load_calculation",
                return_value=VASPData(
                    procar=Mock(),
                    kpoints=Mock(),
                    outcar=None,
                    structure=Mock(),
                ),
            ) as load_calculation,
        ):
            data_source.return_value.__enter__.return_value = self.tmp_dir
            dft.load(reload=True, ignore_outcar=True)

        load_calculation.assert_called_once_with(
            self.tmp_dir,
            CalculationType.BS_KPATH,
            show_progress=False,
            ignore_outcar=True,
        )

    def test_calculation_loaders_receive_ignore_outcar(self):
        path = self.tmp_dir
        with (
            patch(
                "pyvasplot.io.loader.load_bs",
                return_value=VASPData(
                    procar=Mock(),
                    kpoints=Mock(),
                    outcar=None,
                    structure=Mock(),
                ),
            ) as load_bs,
            patch(
                "pyvasplot.io.loader.load_hse",
                return_value=VASPData(
                    procar=Mock(),
                    kpoints=Mock(),
                    outcar=None,
                    structure=Mock(),
                ),
            ) as load_hse,
            patch(
                "pyvasplot.io.loader.load_kxky",
                return_value=VASPData(
                    procar=Mock(),
                    kpoints=Mock(),
                    outcar=None,
                    structure=Mock(),
                ),
            ) as load_kxky,
        ):
            _load_calculation(path, CalculationType.BS, ignore_outcar=True)
            _load_calculation(path, CalculationType.HSE06, ignore_outcar=True)
            _load_calculation(path, CalculationType.KXKY, ignore_outcar=True)

        load_bs.assert_called_once_with(
            path,
            CalculationType.BS,
            ignore_outcar=True,
        )
        load_hse.assert_called_once_with(
            path,
            CalculationType.HSE06,
            ignore_outcar=True,
        )
        load_kxky.assert_called_once_with(
            path,
            show_progress=False,
            ignore_outcar=True,
        )

    def test_ignore_outcar_does_not_change_cache_hits(self):
        cache_path = self.tmp_dir / "cached.pkl"
        with cache_path.open("wb") as file:
            dill.dump(
                VASPData(
                    procar=Mock(),
                    kpoints=Mock(),
                    outcar="cached OUTCAR",
                    structure=Mock(),
                ),
                file,
            )

        with patch("pyvasplot.io.loader.DataSource") as data_source:
            data = load(
                path="source",
                calculation_type=CalculationType.BS_KPATH,
                cache_path=cache_path,
                ignore_outcar=True,
            )

        data_source.assert_not_called()
        self.assertEqual(data.outcar, "cached OUTCAR")

    def test_paths_and_representations(self):
        """Expose absolute paths and safe object representations."""

        dft = PyVASP(
            self.test_data_zip,
            sub_path="BS_MGKM",
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        self.assertTrue(dft.full_path.is_absolute())
        self.assertEqual(
            dft.full_data_path,
            dft.full_path / "BS_MGKM",
        )
        self.assertTrue(dft.full_local_dir.is_absolute())
        self.assertTrue(dft.full_cache_path.is_absolute())
        self.assertNotIn("_None", dft.name)
        self.assertIn(str(dft.full_data_path), str(dft))
        self.assertIn(str(dft.full_cache_path), str(dft))
        self.assertIn("PyVASP(", repr(dft))

    def test_invalid_path(self):
        """An invalid input path should raise an appropriate error."""

        dft = PyVASP(
            self.tmp_dir / "does_not_exist",
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        with self.assertRaises((FileNotFoundError, ValueError)):
            dft.load(reload=True)

    def test_required_data_properties_require_loaded_data(self):
        dft = PyVASP(
            self.test_data_dir,
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        with self.assertRaisesRegex(RuntimeError, "PROCAR data has not been loaded"):
            _ = dft.procar_data
        with self.assertRaisesRegex(RuntimeError, "KPOINTS data has not been loaded"):
            _ = dft.kpoints
        with self.assertRaisesRegex(RuntimeError, "Structure has not been loaded"):
            _ = dft.structure
        self.assertIsNone(dft.outcar)

    def test_energy_reference_includes_manual_shift(self):
        dft = PyVASP(
            self.test_data_dir,
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        with self.assertRaisesRegex(ValueError, "Fermi energy was not loaded"):
            _ = dft.energy_reference

        dft.efermi = 1.25
        dft.eshift = 0.5

        self.assertEqual(dft.energy_reference, 1.75)

    def test_invalid_zip_subpath(self):
        """An invalid calculation path inside a ZIP should fail."""

        dft = PyVASP(
            self.test_data_zip,
            sub_path="does_not_exist",
            calculation_type="BS_KPATH",
            local_dir=self.cache_dir,
        )

        with self.assertRaises(FileNotFoundError):
            dft.load(reload=True)

    def test_invalid_calculation_type(self):
        """An unsupported calculation type should be rejected."""

        with self.assertRaises(ValueError):
            PyVASP(
                self.test_data_zip,
                sub_path="BS_MGKM",
                calculation_type="invalid",
                local_dir=self.cache_dir,
            )


if __name__ == "__main__":
    unittest.main()
