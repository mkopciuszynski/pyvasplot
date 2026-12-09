import tempfile
import unittest
from pathlib import Path

from pyvasplot.io.kxky import _sort_indexed_files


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
