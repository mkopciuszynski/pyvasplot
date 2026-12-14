from typing import Literal

ENERGY_LABEL = r"$E - E_F$ (eV)"
K_LABEL = r"$k$"

_K_COMPONENT_LABELS = {
    "x": r"$k_x$",
    "y": r"$k_y$",
}


def k_component_label(
    component: Literal["x", "y"],
    *,
    normalized: bool,
) -> str:
    label = _K_COMPONENT_LABELS[component]
    return label if normalized else f"{label} (1/Å)"
