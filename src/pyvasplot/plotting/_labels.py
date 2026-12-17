from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pyvasplot.pyvasp import PyVASP

ENERGY_LABEL = r"$E - E_F$"
ENERGY_UNIT = "eV"
K_LABEL = r"$k$"
K_UNIT = "1/Å"

_K_COMPONENT_LABELS = {
    "x": r"$k_x$",
    "y": r"$k_y$",
}


def format_axis_label(label: str, unit: str | None = None) -> str:
    """Append a unit to an axis label when one is provided."""
    if unit is None:
        return label
    return f"{label} ({unit})"


def k_component_label(
    component: Literal["x", "y"],
    *,
    normalized: bool,
) -> str:
    label = _K_COMPONENT_LABELS[component]
    return format_axis_label(label, None if normalized else K_UNIT)


def generate_labels(
    dft: PyVASP,
    kx: NDArray,
) -> tuple[list[float], list[str]]:
    """Generate x-axis positions and labels for a k-path plot."""
    num_kpts = dft.num_kpts

    x_labels_pos = list(np.append(kx[::num_kpts], kx[-1]))

    kpoint_labels = dft.kpoints.labels
    if kpoint_labels is None:
        return x_labels_pos, []

    labels = list(kpoint_labels)
    labels = [labels[0]] + labels[1::2]
    labels = _convert_to_tex(labels)

    return x_labels_pos, labels


def _convert_to_tex(labels: list[str]) -> list[str]:
    """Convert special k-point labels to matplotlib-friendly labels."""
    tex_labels = {
        "Gamma": r"$\Gamma$",
        "\\Gamma": r"$\Gamma$",
    }

    return [tex_labels.get(label, label) for label in labels]
