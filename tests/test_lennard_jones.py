"""Milestone 0, acceptance criteria 7 and 8: Lennard-Jones against ASE, and
finite differences.

docs/theory/00_formulation.qmd, "Invariants and checks" and "Tolerances".
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
import numpy.typing as npt
import pytest
import torch
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.neighborlist import neighbor_list
from torch_geometric.data import Batch

from gpmlip import StructureGraph, energy_and_derivatives, lennard_jones
from tests.structures import (
    AR_EPSILON,
    AR_R_CUT,
    AR_SIGMA,
    ARGON_CASES,
    distance_to_cutoff,
    shortest_distance,
    single_batch,
)

ARGON_IDS = [name for name, _, _ in ARGON_CASES]
LJ = partial(lennard_jones, sigma=AR_SIGMA, epsilon=AR_EPSILON, r_cut=AR_R_CUT)

RTOL = 1e-12  # LJ against ASE: relative part
SCALE = 1e-12  # LJ against ASE: times the sum of the magnitudes of the terms
FD_STEP = 1e-4  # Å for positions, dimensionless for strain
FD_TOL = 1e-6  # eV/Å for forces, eV/Å³ for stress


def ase_results(atoms: Atoms, stress: bool) -> dict[str, npt.NDArray[np.float64]]:
    atoms = atoms.copy()
    atoms.calc = LennardJones(
        sigma=AR_SIGMA, epsilon=AR_EPSILON, rc=AR_R_CUT, smooth=False
    )
    results = {
        "energy": np.array([atoms.get_potential_energy()]),
        "forces": atoms.get_forces(),
    }
    if stress:
        results["stress"] = atoms.get_stress(voigt=False)
    return results


def term_scales(atoms: Atoms) -> dict[str, float]:
    """Sums of the magnitudes of the pair terms, which set the absolute part
    of the LJ tolerances (theory post, Tolerances)."""
    r = neighbor_list("d", atoms, AR_R_CUT)
    s6 = (AR_SIGMA / r) ** 6
    u = 4 * AR_EPSILON * (s6**2 - s6)
    du = 4 * AR_EPSILON * (-12 * s6**2 + 6 * s6) / r
    volume = abs(np.linalg.det(atoms.cell.array)) if atoms.cell.rank == 3 else np.nan
    return {
        "energy": float(np.abs(u).sum()),
        "forces": float(np.abs(du).sum()),
        "stress": float((np.abs(du) * r).sum() / volume),
    }


def check_preconditions(atoms: Atoms) -> None:
    """Distances >= 0.9 sigma and every pair >= 0.01 Å from the cutoff."""
    assert shortest_distance(atoms) >= 0.9 * AR_SIGMA
    assert distance_to_cutoff(atoms, AR_R_CUT) >= 0.01


# Criterion 7: Lennard-Jones against ASE, one graph at a time and batched.


@pytest.mark.parametrize(("name", "build", "has_stress"), ARGON_CASES, ids=ARGON_IDS)
def test_lennard_jones_matches_ase(
    name: str, build: Callable[[], Atoms], has_stress: bool
) -> None:
    atoms = build()
    check_preconditions(atoms)
    batch = single_batch(StructureGraph.from_atoms(atoms, AR_R_CUT))
    ours = energy_and_derivatives(LJ, batch, forces=True, stress=has_stress)
    reference = ase_results(atoms, stress=has_stress)
    scales = term_scales(atoms)
    for key in reference:
        np.testing.assert_allclose(
            ours[key].detach().numpy().reshape(reference[key].shape),
            reference[key],
            rtol=RTOL,
            atol=SCALE * scales[key],
            err_msg=key,
        )


def test_lennard_jones_matches_ase_batched() -> None:
    structures = [(build(), has_stress) for _, build, has_stress in ARGON_CASES]
    batch = Batch.from_data_list(
        [StructureGraph.from_atoms(a, AR_R_CUT) for a, _ in structures]
    )
    ours = energy_and_derivatives(LJ, batch, forces=True, stress=False)
    forces = torch.split(ours["forces"], batch.ptr.diff().tolist())
    for k, (atoms, _) in enumerate(structures):
        reference = ase_results(atoms, stress=False)
        scales = term_scales(atoms)
        np.testing.assert_allclose(
            ours["energy"][k].item(),
            reference["energy"][0],
            rtol=RTOL,
            atol=SCALE * scales["energy"],
        )
        np.testing.assert_allclose(
            forces[k].detach().numpy(),
            reference["forces"],
            rtol=RTOL,
            atol=SCALE * scales["forces"],
        )


def test_lennard_jones_stress_batched() -> None:
    periodic = [build() for _, build, has_stress in ARGON_CASES if has_stress]
    batch = Batch.from_data_list(
        [StructureGraph.from_atoms(a, AR_R_CUT) for a in periodic]
    )
    ours = energy_and_derivatives(LJ, batch, forces=False, stress=True)
    for k, atoms in enumerate(periodic):
        np.testing.assert_allclose(
            ours["stress"][k].detach().numpy(),
            ase_results(atoms, stress=True)["stress"],
            rtol=RTOL,
            atol=SCALE * term_scales(atoms)["stress"],
        )


# Criterion 8: finite differences on a fixed graph.


def energy_at(batch: Batch, pos: torch.Tensor, cell: torch.Tensor) -> float:
    return float(LJ(batch, pos, cell).sum())


@pytest.mark.parametrize(("name", "build", "has_stress"), ARGON_CASES, ids=ARGON_IDS)
def test_forces_equal_finite_differences(
    name: str, build: Callable[[], Atoms], has_stress: bool
) -> None:
    atoms = build()
    check_preconditions(atoms)
    batch = single_batch(StructureGraph.from_atoms(atoms, AR_R_CUT))
    forces = energy_and_derivatives(LJ, batch, forces=True)["forces"].detach()
    pos, cell = batch.pos, batch.cell
    for atom in range(len(atoms)):
        for axis in range(3):
            step = torch.zeros_like(pos)
            step[atom, axis] = FD_STEP
            difference = energy_at(batch, pos + step, cell) - energy_at(
                batch, pos - step, cell
            )
            fd_force = -difference / (2 * FD_STEP)
            assert abs(forces[atom, axis].item() - fd_force) <= FD_TOL


@pytest.mark.parametrize(
    ("name", "build", "has_stress"),
    [c for c in ARGON_CASES if c[2]],
    ids=[c[0] for c in ARGON_CASES if c[2]],
)
def test_stress_equals_finite_differences(
    name: str, build: Callable[[], Atoms], has_stress: bool
) -> None:
    atoms = build()
    check_preconditions(atoms)
    batch = single_batch(StructureGraph.from_atoms(atoms, AR_R_CUT))
    stress = energy_and_derivatives(LJ, batch, forces=False, stress=True)["stress"]
    volume = abs(np.linalg.det(atoms.cell.array))
    pos, cell = batch.pos, batch.cell
    identity = torch.eye(3, dtype=torch.float64)
    for a in range(3):
        for b in range(3):
            strain = torch.zeros(3, 3, dtype=torch.float64)
            strain[a, b] = FD_STEP
            plus, minus = identity + strain, identity - strain
            difference = energy_at(batch, pos @ plus, cell @ plus) - energy_at(
                batch, pos @ minus, cell @ minus
            )
            fd_stress = difference / (2 * FD_STEP) / volume
            assert abs(stress[0, a, b].item() - fd_stress) <= FD_TOL
