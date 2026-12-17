import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from pyvasplot import PyVASP
from pyvasplot.analysis.kpath import generate_kpath_bands
from pyvasplot.plotting import plot_bands, plot_kpath
from pyvasplot.plotting.kpath import _reciprocal_lattice_points
from pyvasplot.plotting.projections import (
    plot_constant_energy_map,
    plot_fat_bands,
    plot_spectral_map,
)
from pyvasplot.plotting.structure import plot_structure

DATA_DIR = Path(__file__).parent / "data"


class TestPlot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_data_dir = DATA_DIR / "Sb_111_GGA_0014"

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp_dir.name) / "dft_local"
        self.dft = PyVASP(
            self.test_data_dir,
            calculation_type="BS_KPATH",
            sub_path="BS_MGKM",
            local_dir=self.cache_dir,
        )
        self.dft.load(reload=True)

    def tearDown(self):
        plt.close("all")

    def test_plot_structure(self):
        axes = plot_structure(self.dft)

        if not isinstance(axes, list):
            self.fail("plot_structure() did not return a list of axes")

        self.assertEqual(len(axes), 3)

        axes[0].figure.clf()

    def test_plot_kpath_scatter_defaults_can_be_overridden(self):
        ax = plot_kpath(self.dft)
        default_markers = ax.collections[0]
        self.assertEqual(default_markers.get_sizes()[0], 3)
        np.testing.assert_allclose(
            default_markers.get_facecolors()[0],
            (1.0, 0.0, 0.0, 1.0),
        )

        ax = plot_kpath(self.dft, s=12, c="blue")
        custom_markers = ax.collections[0]
        self.assertEqual(custom_markers.get_sizes()[0], 12)
        np.testing.assert_allclose(
            custom_markers.get_facecolors()[0],
            (0.0, 0.0, 1.0, 1.0),
        )

    def test_plot_kpath_line_settings_are_independent(self):
        ax = plot_kpath(
            self.dft,
            path_kwargs={
                "color": "black",
                "linestyle": "--",
                "linewidth": 2.5,
            },
        )

        path_line = ax.lines[0]
        self.assertEqual(path_line.get_linestyle(), "--")
        self.assertEqual(path_line.get_color(), "black")
        self.assertEqual(path_line.get_linewidth(), 2.5)

    def test_plot_kpath_lattice_points_use_axis_limit(self):
        x, y = _reciprocal_lattice_points(
            np.diag([0.5, 0.5, 1.0]),
            k_limit=1.0,
        )

        self.assertEqual(len(x), 25)
        self.assertEqual(len(y), 25)
        self.assertLessEqual(np.max(np.abs(x)), 1.0)
        self.assertLessEqual(np.max(np.abs(y)), 1.0)

    def test_plot_bands_contains_all_bands(self):
        """The plot should contain one line for every band."""
        ax = plot_bands(
            self.dft,
            e_min=-50,
            e_max=50,
        )

        self.assertEqual(
            len(ax.lines),
            self.dft.nbands,
        )

    def test_plot_bands_line_kwargs_include_overridable_defaults(self):
        ax = plot_bands(self.dft, color="blue", linestyle="--")

        self.assertEqual(ax.lines[0].get_color(), "blue")
        self.assertEqual(ax.lines[0].get_linestyle(), "--")

        ax = plot_bands(self.dft)
        self.assertEqual(ax.lines[0].get_color(), "k")
        self.assertEqual(ax.lines[0].get_linestyle(), "-")

    def test_plot_bands_uses_loaded_kpath_and_all_band_data(self):
        """Every plotted line should use the loaded k-path and energies."""
        ax = plot_bands(
            self.dft,
            e_min=-50,
            e_max=50,
        )

        expected_kx, expected_bands = generate_kpath_bands(self.dft)

        self.assertEqual(len(ax.lines), expected_bands.shape[1])
        for band_index, line in enumerate(ax.lines):
            np.testing.assert_allclose(np.asarray(line.get_xdata()), expected_kx)
            np.testing.assert_allclose(
                np.asarray(line.get_ydata()),
                expected_bands[:, band_index] - self.dft.efermi - self.dft.eshift,
            )

    def test_plot_bands_energy_values(self):
        """The plotted energies should equal E - EF - eshift."""
        ax = plot_bands(
            self.dft,
            e_min=-50,
            e_max=50,
        )

        y_data = np.asarray(ax.lines[0].get_ydata())

        expected = self.dft.eigenvalues[:, 0] - self.dft.efermi - self.dft.eshift

        np.testing.assert_allclose(
            y_data,
            expected,
        )

    def test_plot_bands_specific_points(self):
        """Check several individual band energies."""
        ax = plot_bands(
            self.dft,
            e_min=-50,
            e_max=50,
        )

        y_data = np.asarray(ax.lines[0].get_ydata())

        for index in [0, 1, 10, -1]:
            expected = (
                self.dft.eigenvalues[index, 0] - self.dft.efermi - self.dft.eshift
            )

            self.assertAlmostEqual(
                y_data[index],
                expected,
            )

    def test_plot_bands_energy_limits(self):
        """The requested energy limits should be applied to the axes."""
        ax = plot_bands(
            self.dft,
            e_min=-50,
            e_max=50,
        )

        self.assertEqual(
            ax.get_ylim(),
            (-50, 50),
        )
        self.assertEqual(ax.get_ylabel(), r"$E - E_F$ (eV)")
        self.assertEqual(ax.get_xlabel(), r"$k$ (1/Å)")

    def test_plot_bands_omits_k_unit_when_normalized(self):
        ax = plot_bands(self.dft, k_section=0, k_norm=1.0)

        self.assertEqual(ax.get_xlabel(), r"$k$")

    def test_plot_spectral_map_forwards_generator_options(self):
        kx = np.linspace(0.0, 1.0, 3)
        energy = np.linspace(-3.0, 1.0, 5)
        data = np.ones((len(kx), len(energy)))

        with patch(
            "pyvasplot.plotting.projections.generate_spectral_map",
            return_value=(data, kx, energy),
        ) as generate_map:
            ax = plot_spectral_map(
                self.dft,
                ions=None,
                orbitals=None,
                k_mirror=True,
                k_flip=True,
                e_broadening=0.2,
                k_broadening=0.3,
            )

        self.assertIsNone(generate_map.call_args.kwargs["ions"])
        self.assertIsNone(generate_map.call_args.kwargs["orbitals"])
        self.assertTrue(generate_map.call_args.kwargs["k_mirror"])
        self.assertTrue(generate_map.call_args.kwargs["k_flip"])
        self.assertEqual(generate_map.call_args.kwargs["e_broadening"], 0.2)
        self.assertEqual(generate_map.call_args.kwargs["k_broadening"], 0.3)
        self.assertEqual(len(ax.collections), 1)
        self.assertEqual(ax.get_xlabel(), r"$k$ (1/Å)")
        self.assertEqual(ax.get_ylabel(), r"$E - E_F$ (eV)")

    def test_plot_spectral_map_omits_dimension_for_normalized_k(self):
        k = np.linspace(0.0, 1.0, 3)
        energy = np.linspace(-3.0, 1.0, 5)
        data = np.ones((len(k), len(energy)))

        with patch(
            "pyvasplot.plotting.projections.generate_spectral_map",
            return_value=(data, k, energy),
        ):
            ax = plot_spectral_map(self.dft, k_norm=1.0)

        self.assertEqual(ax.get_xlabel(), r"$k$")

    def test_plot_fat_bands_filters_and_scales_projection_dots(self):
        k = np.array([0.0, 1.0])
        energy = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
        projection = np.array([[0.0, 0.1, 0.19], [0.4, 0.5, 0.6]])

        with patch(
            "pyvasplot.plotting.projections.generate_projected_bands",
            return_value=(k, energy, projection),
        ):
            ax = plot_fat_bands(
                self.dft,
                projection_cutoff=0.2,
                marker_scale=10.0,
                c="red",
            )

        points = ax.collections[0]
        np.testing.assert_allclose(
            points.get_offsets(), [[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]]
        )
        np.testing.assert_allclose(points.get_sizes(), [400.0, 500.0, 600.0])

    def test_plot_constant_energy_forwards_map_options(self):
        kx = np.linspace(0.0, 1.0, 3)
        ky = np.linspace(0.0, 1.0, 4)
        data = np.ones((len(kx), len(ky)))

        with patch(
            "pyvasplot.plotting.projections.generate_constant_energy_map",
            return_value=(data, kx, ky),
        ) as generate_map:
            plot_constant_energy_map(
                self.dft,
                kx_norm=1.0,
                ky_norm=1.0,
                e_cut=-0.2,
                e_broadening=0.3,
                k_broadening=0.04,
                kx_mirror=False,
                ky_mirror=False,
            )

        self.assertEqual(generate_map.call_args.kwargs["e_cut"], -0.2)
        self.assertEqual(generate_map.call_args.kwargs["e_broadening"], 0.3)
        self.assertEqual(generate_map.call_args.kwargs["k_broadening"], 0.04)
        self.assertFalse(generate_map.call_args.kwargs["kx_mirror"])
        self.assertFalse(generate_map.call_args.kwargs["ky_mirror"])

    def test_plot_constant_energy_mirrors_each_axis_independently(self):
        kx = np.array([0.0, 1.0])
        ky = np.array([0.0, 0.5, 2.0])
        data = np.arange(1, 7).reshape(2, 3)
        mirrored_kx = np.concatenate((data[1:2, :], data), axis=0)
        mirrored_kx_coordinates = np.array([-1.0, 0.0, 1.0])

        with patch(
            "pyvasplot.plotting.projections.generate_constant_energy_map",
            return_value=(mirrored_kx, mirrored_kx_coordinates, ky),
        ):
            ax = plot_constant_energy_map(
                self.dft,
                kx_norm=1.0,
                ky_norm=2.0,
                kx_mirror=True,
            )

        mesh = ax.collections[0]
        self.assertEqual(mesh.get_array().shape, (3, 3))
        coordinates = mesh.get_coordinates()
        np.testing.assert_allclose(
            coordinates[0, :, 0],
            [-1.5, -0.5, 0.5, 1.5],
        )
        np.testing.assert_allclose(
            coordinates[:, 0, 1],
            [-0.25, 0.25, 1.25, 2.75],
        )

        mirrored_ky = np.concatenate((data[:, 1:][:, ::-1], data), axis=1)
        mirrored_ky_coordinates = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        with patch(
            "pyvasplot.plotting.projections.generate_constant_energy_map",
            return_value=(mirrored_ky, kx, mirrored_ky_coordinates),
        ):
            ax = plot_constant_energy_map(
                self.dft,
                kx_norm=1.0,
                ky_norm=2.0,
                ky_mirror=True,
            )

        mesh = ax.collections[0]
        self.assertEqual(mesh.get_array().shape, (5, 2))
        coordinates = mesh.get_coordinates()
        np.testing.assert_allclose(
            coordinates[0, :, 0],
            [-0.5, 0.5, 1.5],
        )
        np.testing.assert_allclose(
            coordinates[:, 0, 1],
            [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
        )

    def test_plot_constant_energy_labels_follow_normalization(self):
        kx = np.array([0.0, 1.0])
        ky = np.array([0.0, 1.0])
        data = np.ones((len(kx), len(ky)))

        with patch(
            "pyvasplot.plotting.projections.generate_constant_energy_map",
            return_value=(data, kx, ky),
        ):
            ax = plot_constant_energy_map(self.dft, kx_norm=1.0, ky_norm=1.0)

        self.assertEqual(ax.get_xlabel(), r"$k_x$")
        self.assertEqual(ax.get_ylabel(), r"$k_y$")

        with patch(
            "pyvasplot.plotting.projections.generate_constant_energy_map",
            return_value=(data, kx, ky),
        ):
            ax = plot_constant_energy_map(self.dft, ky_norm=1.0)

        self.assertEqual(ax.get_xlabel(), r"$k_x$ (1/Å)")
        self.assertEqual(ax.get_ylabel(), r"$k_y$")


if __name__ == "__main__":
    unittest.main()
