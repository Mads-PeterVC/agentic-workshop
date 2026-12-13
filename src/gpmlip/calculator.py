"""ASE calculator for a fitted posterior.

See docs/theory/02_exact_gp_energies.qmd, section "ASE calculator".
"""

from __future__ import annotations

from typing import Any

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from gpmlip.exact import ExactPosterior


class GPCalculator(Calculator):
    """Energy, forces, stress and uncertainties of a posterior.

    Stress only for structures periodic in all three directions
    (PropertyNotImplementedError otherwise).
    """

    implemented_properties = [
        "energy",
        "free_energy",
        "forces",
        "stress",
        "energy_std",
        "energy_std_gradient",
        "forces_covariance",
        "forces_std",
    ]

    def __init__(
        self,
        posterior: ExactPosterior,
        energy_std_gradient: bool = False,
        forces_covariance: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[no-untyped-call]  # ASE is unannotated
        raise NotImplementedError

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        raise NotImplementedError
