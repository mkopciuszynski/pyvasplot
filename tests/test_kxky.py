import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np

from pyvasplot.analysis import generate_procar_kxky_map
from pyvasplot.analysis.projections import generate_procar_map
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
            self.assertIsNone(data.procar)
            self.assertIsNone(data.outcar)
            self.assertIsNone(data.kpoints)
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
    def test_requires_multiple_ky_slices_and_preserves_selection(self):
        dft = Mock()
        dft.kxky = Mock()
        dft.selected_ky = 0
        dft.nky = 1

        with self.assertRaisesRegex(ValueError, "n_ky must be at least 2"):
            generate_procar_kxky_map(dft)

        self.assertEqual(dft.selected_ky, 0)

    def test_returns_map_and_coordinates_and_restores_selected_ky(self):
        dft = Mock()
        dft.kxky = Mock()
        dft.selected_ky = 1
        dft.nky = 2
        dft.kynorm = 2.0
        dft.procar.orbitals = ["s"]

        kx = np.array([0.0, 1.0])
        bands = np.zeros((2, 1))
        procar_data = np.zeros((2, 1, 1, 1))

        def make_energy_map(dft, *_):
            return np.full((2, 10), dft.selected_ky + 1.0)

        with (
            patch(
                "pyvasplot.analysis.projections._prepare_projection_data",
                return_value=(kx, bands, procar_data),
            ),
            patch("pyvasplot.analysis.projections._project_procar"),
            patch(
                "pyvasplot.analysis.projections._make_energy_map",
                side_effect=make_energy_map,
            ),
        ):
            data, kx_coordinates, ky_coordinates = generate_procar_kxky_map(
                dft,
                ek_size=10,
                kx_interpolation_factor=2,
                ky_interpolation_factor=2,
            )

        np.testing.assert_allclose(data, [[1.0, 1.5, 2.0]] * 3)
        np.testing.assert_allclose(kx_coordinates, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(ky_coordinates, [0.0, 1.0, 2.0])
        self.assertEqual(data.shape, (len(kx_coordinates), len(ky_coordinates)))
        self.assertEqual(dft.selected_ky, 1)

    def test_ky_spline_is_skipped_without_a_positive_ky_extent(self):
        dft = Mock()
        dft.kxky = Mock()
        dft.selected_ky = 0
        dft.nky = 2
        dft.kynorm = 0.0
        dft.procar.orbitals = ["s"]

        kx = np.array([0.0, 1.0])
        bands = np.zeros((2, 1))
        procar_data = np.zeros((2, 1, 1, 1))

        def make_energy_map(dft, *_):
            return np.full((2, 10), dft.selected_ky + 1.0)

        with (
            patch(
                "pyvasplot.analysis.projections._prepare_projection_data",
                return_value=(kx, bands, procar_data),
            ),
            patch("pyvasplot.analysis.projections._project_procar"),
            patch(
                "pyvasplot.analysis.projections._make_energy_map",
                side_effect=make_energy_map,
            ),
        ):
            data, _, ky_coordinates = generate_procar_kxky_map(
                dft,
                ek_size=10,
            )

        self.assertEqual(data.shape, (2, 2))
        np.testing.assert_allclose(ky_coordinates, [0.0, 0.0])

        with (
            patch(
                "pyvasplot.analysis.projections._prepare_projection_data",
                return_value=(kx, bands, procar_data),
            ),
            patch("pyvasplot.analysis.projections._project_procar"),
            patch(
                "pyvasplot.analysis.projections._make_energy_map",
                side_effect=make_energy_map,
            ),
            self.assertRaisesRegex(ValueError, "ky coordinates must be strictly increasing"),
        ):
            generate_procar_kxky_map(
                dft,
                ek_size=10,
                ky_interpolation_factor=2,
            )

    def test_ky_interpolation_is_independent_of_kx_interpolation(self):
        dft = Mock()
        dft.kxky = Mock()
        dft.selected_ky = 0
        dft.nky = 2
        dft.kynorm = 2.0
        dft.procar.orbitals = ["s"]

        kx = np.array([0.0, 1.0])
        bands = np.zeros((2, 1))
        procar_data = np.zeros((2, 1, 1, 1))

        def make_energy_map(dft, *_):
            return np.full((2, 10), dft.selected_ky + 1.0)

        with (
            patch(
                "pyvasplot.analysis.projections._prepare_projection_data",
                return_value=(kx, bands, procar_data),
            ),
            patch("pyvasplot.analysis.projections._project_procar"),
            patch(
                "pyvasplot.analysis.projections._make_energy_map",
                side_effect=make_energy_map,
            ),
        ):
            data, kx_coordinates, ky_coordinates = generate_procar_kxky_map(
                dft,
                ek_size=10,
                ky_interpolation_factor=2,
            )

        self.assertEqual(data.shape, (2, 3))
        np.testing.assert_allclose(kx_coordinates, [0.0, 1.0])
        np.testing.assert_allclose(ky_coordinates, [0.0, 1.0, 2.0])
        self.assertEqual(data.shape, (len(kx_coordinates), len(ky_coordinates)))

    def test_map_interpolation_factor_subdivides_each_interval(self):
        dft = Mock()
        dft.procar.orbitals = ["s"]
        kx = np.array([0.0, 1.0, 2.0])
        bands = np.zeros((3, 1))
        procar_data = np.zeros((3, 1, 1, 1))
        procar_map = np.arange(9.0).reshape(3, 3)

        with (
            patch(
                "pyvasplot.analysis.projections._prepare_projection_data",
                return_value=(kx, bands, procar_data),
            ),
            patch("pyvasplot.analysis.projections._project_procar"),
            patch(
                "pyvasplot.analysis.projections._make_energy_map",
                return_value=procar_map,
            ),
        ):
            data, kx_coordinates, _ = generate_procar_map(
                dft,
                ek_size=3,
                k_interpolation_factor=2,
            )

        self.assertEqual(data.shape, (5, 3))
        np.testing.assert_allclose(kx_coordinates, [0.0, 0.5, 1.0, 1.5, 2.0])

    def test_map_generators_reject_non_positive_or_non_integer_factors(self):
        for factor in (0, -1, 1.5, True):
            with (
                self.subTest(generator="generate_procar_map", factor=factor),
                self.assertRaisesRegex(
                    ValueError,
                    "k_interpolation_factor must be a positive integer",
                ),
            ):
                generate_procar_map(
                    Mock(),
                    k_interpolation_factor=factor,
                )

            for name in ("kx_interpolation_factor", "ky_interpolation_factor"):
                with (
                    self.subTest(generator=name, factor=factor),
                    self.assertRaisesRegex(
                        ValueError,
                        f"{name} must be a positive integer",
                    ),
                ):
                    generate_procar_kxky_map(
                        Mock(kxky=Mock()),
                        **{name: factor},
                    )
