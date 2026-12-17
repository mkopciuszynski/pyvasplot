import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np

from pyvasplot.analysis import generate_constant_energy_map
from pyvasplot.analysis.projections import mirror_kxky_map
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
    def test_loads_without_outcars_and_keeps_kxky_data_as_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            self._create_indexed_files(path, "PROCAR", [1, 2])
            self._create_indexed_files(path, "KPOINTS", [1, 2])
            procar_objects = [Mock(), Mock()]
            kpoints_objects = [Mock(), Mock()]

            with (
                patch(
                    "pyvasplot.io.kxky.Procar",
                    side_effect=procar_objects,
                ) as procar_parser,
                patch("pyvasplot.io.kxky.Outcar") as outcar_parser,
                patch(
                    "pyvasplot.io.kxky.Kpoints.from_file",
                    side_effect=kpoints_objects,
                ),
                patch("pyvasplot.io.kxky.IStructure.from_file"),
            ):
                data = load_kxky(path)

            procar_parser.assert_has_calls(
                [call(path / "PROCAR.1"), call(path / "PROCAR.2")]
            )
            outcar_parser.assert_not_called()
            self.assertIs(data.procar, procar_objects[0])
            self.assertIsNone(data.outcar)
            self.assertIs(data.kpoints, kpoints_objects[0])
            self.assertEqual(len(data.kxky.slices), 2)
            self.assertTrue(
                all(slice_data.outcar is None for slice_data in data.kxky.slices)
            )

            dft = PyVASP(".", calculation_type="KXKY", local_dir=path / "cache")
            dft._data = data
            self.assertIs(dft.procar, procar_objects[0])
            self.assertIsNone(dft.efermi)
            dft.efermi = 1.25
            dft.selected_ky = 1
            self.assertEqual(dft.efermi, 1.25)
            dft.efermi = None
            self.assertIsNone(dft.efermi)

    def test_ignores_all_outcars_when_the_set_is_incomplete(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            self._create_indexed_files(path, "PROCAR", [1, 2])
            self._create_indexed_files(path, "KPOINTS", [1, 2])
            self._create_indexed_files(path, "OUTCAR", [1])

            with (
                patch("pyvasplot.io.kxky.Procar"),
                patch("pyvasplot.io.kxky.Outcar") as outcar_parser,
                patch("pyvasplot.io.kxky.Kpoints.from_file"),
                patch("pyvasplot.io.kxky.IStructure.from_file"),
                self.assertWarnsRegex(UserWarning, "Ignoring incomplete"),
            ):
                data = load_kxky(path)

        outcar_parser.assert_not_called()
        self.assertTrue(
            all(slice_data.outcar is None for slice_data in data.kxky.slices)
        )

    def test_ignore_outcar_skips_discovery(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            self._create_indexed_files(path, "PROCAR", [1])
            self._create_indexed_files(path, "KPOINTS", [1])
            (path / "OUTCAR.backup").touch()

            with (
                patch("pyvasplot.io.kxky.Procar"),
                patch("pyvasplot.io.kxky.Outcar") as outcar_parser,
                patch("pyvasplot.io.kxky.Kpoints.from_file"),
                patch("pyvasplot.io.kxky.IStructure.from_file"),
            ):
                data = load_kxky(path, ignore_outcar=True)

        outcar_parser.assert_not_called()
        self.assertTrue(
            all(slice_data.outcar is None for slice_data in data.kxky.slices)
        )

    def test_matches_complete_outcars_by_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            self._create_indexed_files(path, "PROCAR", [1, 3])
            self._create_indexed_files(path, "KPOINTS", [1, 3])
            self._create_indexed_files(path, "OUTCAR", [1, 3])
            outcar_objects = [Mock(efermi=0.25), Mock(efermi=0.75)]

            with (
                patch("pyvasplot.io.kxky.Procar"),
                patch(
                    "pyvasplot.io.kxky.Outcar",
                    side_effect=outcar_objects,
                ) as outcar_parser,
                patch("pyvasplot.io.kxky.Kpoints.from_file"),
                patch("pyvasplot.io.kxky.IStructure.from_file"),
            ):
                data = load_kxky(path)

        outcar_parser.assert_has_calls(
            [call(path / "OUTCAR.1"), call(path / "OUTCAR.3")]
        )
        self.assertEqual([slice_data.ky for slice_data in data.kxky.slices], [0, 1])

        dft = PyVASP(".", calculation_type="KXKY", local_dir=path / "cache")
        dft._data = data
        dft.selected_ky = 1
        self.assertEqual(dft.efermi, 0.75)
        dft.efermi = 1.25
        dft.selected_ky = 0
        self.assertEqual(dft.efermi, 1.25)

    def test_rejects_mismatched_required_file_indices(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            self._create_indexed_files(path, "PROCAR", [1, 2])
            self._create_indexed_files(path, "KPOINTS", [1, 3])

            with self.assertRaisesRegex(ValueError, "PROCAR/KPOINTS index mismatch"):
                load_kxky(path)

    @staticmethod
    def _create_indexed_files(path: Path, prefix: str, indices: list[int]) -> None:
        for index in indices:
            (path / f"{prefix}.{index}").touch()


class TestGenerateProcarKxkyMap(unittest.TestCase):
    def setUp(self):
        self.dft = Mock(
            kxky=Mock(),
            selected_ky=1,
            nky=2,
            kynorm=1.0,
            energy_reference=0.0,
            procar_orbitals=["s"],
        )
        self.kx = np.array([0.0, 1.0])
        self.bands = np.zeros((2, 1))
        self.procar_data = np.zeros((2, 1, 1, 1))

    def test_requires_multiple_ky_slices(self):
        dft = Mock(kxky=Mock(), nky=1)

        with self.assertRaisesRegex(ValueError, "At least two ky slices"):
            generate_constant_energy_map(dft)

    def test_builds_map_and_restores_selected_ky(self):
        selected_indices = []

        def prepare_data(dft, **_):
            selected_indices.append(dft.selected_ky)
            return self.kx, self.bands, self.procar_data

        with (
            patch(
                "pyvasplot.analysis.projections.prepare_projection_data",
                side_effect=prepare_data,
            ),
            patch(
                "pyvasplot.analysis.projections.project_procar",
                side_effect=[np.ones((2, 1)), np.ones((2, 1)) * 2],
            ),
        ):
            result = generate_constant_energy_map(
                self.dft,
                e_broadening=1.0,
                k_broadening=0.0,
                n_kx_points=3,
                n_ky_points=3,
                kx_mirror=False,
                ky_mirror=False,
            )

        self.assertEqual(selected_indices, [0, 1])
        self.assertEqual(self.dft.selected_ky, 1)
        self.assertEqual(result.intensity.shape, (3, 3))
        np.testing.assert_allclose(result.kx, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(result.ky, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(result.intensity, [[1.0, 1.5, 2.0]] * 3)

    def test_rejects_different_kx_coordinates_and_restores_selection(self):
        shifted_kx = np.array([0.0, 1.1])
        with (
            patch(
                "pyvasplot.analysis.projections.prepare_projection_data",
                side_effect=[
                    (self.kx, self.bands, self.procar_data),
                    (shifted_kx, self.bands, self.procar_data),
                ],
            ),
            patch("pyvasplot.analysis.projections.project_procar"),
            self.assertRaisesRegex(
                ValueError,
                "kx coordinates must be identical across ky slices",
            ),
        ):
            generate_constant_energy_map(self.dft)

        self.assertEqual(self.dft.selected_ky, 1)


class TestMirrorKxkyMap(unittest.TestCase):
    def test_mirrors_map_and_coordinates_without_repeating_zero(self):
        data = np.arange(1, 10).reshape(3, 3)

        mirrored, kx, ky = mirror_kxky_map(
            data,
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 1.0, 2.0]),
        )

        expected = np.array(
            [
                [9, 8, 7, 8, 9],
                [6, 5, 4, 5, 6],
                [3, 2, 1, 2, 3],
                [6, 5, 4, 5, 6],
                [9, 8, 7, 8, 9],
            ]
        )
        np.testing.assert_array_equal(mirrored, expected)
        np.testing.assert_array_equal(kx, [-2.0, -1.0, 0.0, 1.0, 2.0])
        np.testing.assert_array_equal(ky, [-2.0, -1.0, 0.0, 1.0, 2.0])

    def test_mirrors_each_axis_independently(self):
        data = np.arange(1, 10).reshape(3, 3)
        coordinates = np.array([0.0, 1.0, 2.0])

        mirrored_kx, kx, ky = mirror_kxky_map(
            data,
            coordinates,
            coordinates,
            kx_mirror=True,
            ky_mirror=False,
        )
        self.assertEqual(mirrored_kx.shape, (5, 3))
        np.testing.assert_array_equal(kx, [-2.0, -1.0, 0.0, 1.0, 2.0])
        np.testing.assert_array_equal(ky, coordinates)

        mirrored_ky, kx, ky = mirror_kxky_map(
            data,
            coordinates,
            coordinates,
            kx_mirror=False,
            ky_mirror=True,
        )
        self.assertEqual(mirrored_ky.shape, (3, 5))
        np.testing.assert_array_equal(kx, coordinates)
        np.testing.assert_array_equal(ky, [-2.0, -1.0, 0.0, 1.0, 2.0])
