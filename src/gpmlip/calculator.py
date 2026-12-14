"""ASE calculator for a fitted posterior.

See docs/theory/02_exact_gp_energies.qmd, section "ASE calculator".
"""

from __future__ import annotations

from typing import Any, Protocol

import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from torch_geometric.data import Batch

from gpmlip.featurizers import Featurizer
from gpmlip.graph import StructureGraph


class Predictor(Protocol):
    """A fitted model that can evaluate the properties requested by ASE."""

    @property
    def featurizer(self) -> Featurizer: ...

    def predict(
        self,
        batch: Batch,
        forces: bool = True,
        stress: bool = False,
        energy_std: bool = True,
        energy_std_gradient: bool = False,
        forces_covariance: bool = False,
    ) -> dict[str, torch.Tensor]: ...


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
        posterior: Predictor,
        energy_std_gradient: bool = False,
        forces_covariance: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[no-untyped-call]  # ASE is unannotated
        self.posterior = posterior
        self.energy_std_gradient = energy_std_gradient
        self.forces_covariance = forces_covariance

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)  # type: ignore[no-untyped-call]  # ASE is unannotated
        assert self.atoms is not None
        graph = StructureGraph.from_atoms(self.atoms, self.posterior.featurizer.cutoff)
        batch = Batch.from_data_list([graph])
        periodic = bool(self.atoms.pbc.all())
        result = self.posterior.predict(
            batch,
            forces=True,
            stress=periodic,
            energy_std=True,
            energy_std_gradient=self.energy_std_gradient,
            forces_covariance=self.forces_covariance,
        )
        energy = float(result["energy"][0])
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": result["forces"].numpy(),
            "energy_std": float(result["energy_std"][0]),
        }
        if periodic:
            stress = result["stress"][0].numpy()
            self.results["stress"] = full_3x3_to_voigt_6_stress(stress)
        for key in ("energy_std_gradient", "forces_covariance", "forces_std"):
            if key in result:
                self.results[key] = result[key].numpy()
