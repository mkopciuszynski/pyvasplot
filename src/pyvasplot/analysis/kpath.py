from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pyvasplot.pyvasp import PyVASP


def generate_kpath_bands(
    dft: PyVASP,
    k_norm: float | None = None,
    k_section: int | None = None,
) -> tuple[NDArray, NDArray]:
    """Generate x coordinates and band energies for a k-path calculation."""

    procar = dft.procar
    if procar is None:
        raise RuntimeError("PROCAR data has not been loaded.")

    bands = dft.eigenvalues

    # These k-points correspond one-to-one with the eigenvalues.
    kpts = np.asarray(procar.kpoints)

    reciprocal_lattice = dft.structure.lattice.reciprocal_lattice.matrix
    kpts_cart = np.dot(kpts, reciprocal_lattice)

    if len(kpts_cart) != len(bands):
        raise ValueError(
            "Number of PROCAR k-points does not match eigenvalues: "
            f"{len(kpts_cart)} != {len(bands)}"
        )

    # Calculate cumulative distance along the actual PROCAR path.
    distances = np.linalg.norm(
        np.diff(kpts_cart, axis=0),
        axis=1,
    )

    kx = np.concatenate(([0.0], np.cumsum(distances)))

    if k_section is None:
        if k_norm is not None:
            raise ValueError("k_norm cannot be used with a complete path.")

        return kx, bands

    sections = _get_kpath_sections(dft)

    if k_section >= len(sections):
        raise ValueError(
            f"k_section={k_section} is out of range. "
            f"Available sections: {len(sections)}"
        )

    start, stop = sections[k_section]

    bands = bands[start:stop]
    kx = kx[start:stop]

    # Start the selected section at zero.
    kx = kx - kx[0]

    if k_norm is not None:
        kx = np.linspace(0.0, k_norm, len(bands))

    return kx, bands


def _get_kpath_sections(
    dft: PyVASP,
) -> list[tuple[int, int]]:
    """
    Determine k-path sections for a line-mode calculation.

    The KPOINTS file defines the number of sections and the number
    of requested points per section. PROCAR contains the actual electronic
    structure data and may contain fewer points because repeated boundary
    points can be removed by the parser.
    """
    procar = dft.procar
    if procar is None:
        raise RuntimeError("PROCAR data has not been loaded.")

    kpoints_data = dft.kpoints
    if kpoints_data is None:
        raise RuntimeError("KPOINTS data has not been loaded.")

    procar_kpts = np.asarray(
        procar.kpoints,
        dtype=float,
    )

    n_procar = len(procar_kpts)

    if n_procar == 0:
        return []

    kpoints = np.asarray(
        kpoints_data.kpts,
        dtype=float,
    )

    if len(kpoints) == 0:
        return [(0, n_procar)]

    if len(kpoints) % 2 != 0:
        raise ValueError("Line-mode KPOINTS must contain pairs of k-points.")

    n_sections = len(kpoints) // 2
    points_per_section = int(kpoints_data.num_kpts)

    if points_per_section <= 0:
        raise ValueError("KPOINTS.num_kpts must be positive.")

    expected_points = n_sections * points_per_section
    n_removed = expected_points - n_procar

    if n_removed < 0:
        raise ValueError(
            "PROCAR contains more k-points than expected from KPOINTS: "
            f"{n_procar} > {expected_points}."
        )

    if n_removed == 0:
        return [
            (
                section * points_per_section,
                (section + 1) * points_per_section,
            )
            for section in range(n_sections)
        ]

    sections: list[tuple[int, int]] = []
    base_length = n_procar // n_sections
    remainder = n_procar % n_sections
    start = 0

    for section in range(n_sections):
        length = base_length

        if section < remainder:
            length += 1

        stop = start + length
        sections.append((start, stop))
        start = stop

    return sections


def _kx_for_sections(
    kpts_cart: NDArray,
    nk_section: int,
) -> NDArray:
    """Generate cumulative distance along the k-path."""
    if kpts_cart.shape[0] % 2 != 0:
        kpts_cart = np.vstack((kpts_cart, kpts_cart[-1]))

    kpts_diff = kpts_cart[1::2] - kpts_cart[0::2]
    kpts_diff_len = np.linalg.norm(kpts_diff, axis=1)
    k_len = np.cumsum(kpts_diff_len)
    sections = zip(
        [0.0] + list(k_len[:-1]),
        k_len,
    )

    return np.concatenate(
        [
            np.linspace(
                start,
                end,
                nk_section,
                endpoint=False,
            )
            for start, end in sections
        ]
    )
