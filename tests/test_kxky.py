import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyvasplot.io.kxky import _sort_indexed_files, load_kxky
from pyvasplot.pyvasp import PyVASP


class TestSortIndexedFiles(unittest.TestCase):
    def test_sorts_dot_underscore_and_unseparated_indices_numerically(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            filenames = ["PROCAR.10", "PROCAR_2", "PROCAR1"]
            for filename in filenames:
                (path / filename).touch()

            sorted_files = _sort_indexed_files(path, "PROCAR*")

        self.assertEqual(
            [file.name for file in sorted_files],
            ["PROCAR1", "PROCAR_2", "PROCAR.10"],
        )

    def test_ignores_unindexed_base_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            (path / "KPOINTS").touch()
            (path / "KPOINTS.1").touch()

            sorted_files = _sort_indexed_files(path, "KPOINTS*")

        self.assertEqual([file.name for file in sorted_files], ["KPOINTS.1"])

    def test_rejects_matching_files_without_a_numeric_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            (path / "PROCAR.backup").touch()

            with self.assertRaisesRegex(ValueError, "PROCAR.backup"):
                _sort_indexed_files(path, "PROCAR*")


class TestLoadKxky(unittest.TestCase):
    def test_warns_and_loads_when_outcars_are_missing(self):
        procar_files = [Path("PROCAR.1"), Path("PROCAR.2")]
        outcar_files = []
        kpoints_files = [Path("KPOINTS.1"), Path("KPOINTS.2")]

        with (
            patch(
                "pyvasplot.io.kxky._sort_indexed_files",
                side_effect=[procar_files, outcar_files, kpoints_files],
            ),
            patch("pyvasplot.io.kxky.Procar"),
            patch("pyvasplot.io.kxky.Outcar"),
            patch("pyvasplot.io.kxky.Kpoints.from_file"),
            patch("pyvasplot.io.kxky.IStructure.from_file"),
            self.assertWarnsRegex(UserWarning, "KXKY file count mismatch"),
        ):
            data = load_kxky(Path("."))

        self.assertEqual(len(data.kxky.slices), 2)
        self.assertIsNone(data.outcar)
        self.assertTrue(all(slice_data.outcar is None for slice_data in data.kxky.slices))

        with tempfile.TemporaryDirectory() as temp_dir:
            dft = PyVASP(".", calculation_type="KXKY", local_dir=temp_dir)
            dft._data = data
            self.assertIsNone(dft.efermi)
            dft.efermi = 1.25
            self.assertEqual(dft.efermi, 1.25)
            dft.efermi = None
            self.assertIsNone(dft.efermi)
