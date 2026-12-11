"""Milestone 0, acceptance criterion 5: conversion from and to ASE.

docs/theory/00_formulation.qmd, "Conversion from and to ASE".
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.stress import voigt_6_to_full_3x3_stress

from gpmlip import StructureGraph
from tests.structures import NEIGHBOUR_CASES, Case, argon_crystal, copper_slab

CASE_IDS = [case.name for case in NEIGHBOUR_CASES]


def labelled(atoms: Atoms, seed: int = 0, **extra: float) -> Atoms:
    """Attach energy, forces and stress, as a DFT code's results would be."""
    rng = np.random.default_rng(seed)
    results: dict[str, object] = {
        "energy": -1.25,
        "forces": rng.normal(size=(len(atoms), 3)),
        "stress": rng.normal(size=6) * 1e-3,
    }
    results.update(extra)
    atoms.calc = SinglePointCalculator(atoms, **results)
    return atoms


@pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=CASE_IDS)
def test_round_trip_is_exact(case: Case) -> None:
    atoms = case.build()
    back = StructureGraph.from_atoms(atoms, case.cutoff).to_atoms()
    assert np.array_equal(back.numbers, atoms.numbers)
    assert np.array_equal(back.positions, atoms.positions)
    assert np.array_equal(back.cell.array, atoms.cell.array)
    assert np.array_equal(back.pbc, atoms.pbc)


def test_labels_are_read() -> None:
    atoms = labelled(copper_slab())
    graph = StructureGraph.from_atoms(atoms, 4.0)
    assert graph.has_energy.tolist() == [True]
    assert graph.energy.tolist() == [-1.25]
    assert torch.equal(graph.forces, torch.as_tensor(atoms.calc.results["forces"]))
    assert graph.force_mask.all()
    assert graph.has_stress.tolist() == [True]
    stress = voigt_6_to_full_3x3_stress(atoms.calc.results["stress"])
    assert torch.equal(graph.stress[0], torch.as_tensor(stress))


def test_label_shapes() -> None:
    atoms = labelled(copper_slab())
    graph = StructureGraph.from_atoms(atoms, 4.0)
    assert graph.energy.shape == (1,)
    assert graph.has_energy.shape == (1,)
    assert graph.forces.shape == (len(atoms), 3)
    assert graph.force_mask.shape == (len(atoms),)
    assert graph.stress.shape == (1, 3, 3)
    assert graph.has_stress.shape == (1,)


def test_missing_labels_are_masked() -> None:
    atoms = copper_slab()  # no calculator
    graph = StructureGraph.from_atoms(atoms, 4.0)
    assert graph.has_energy.tolist() == [False]
    assert not graph.force_mask.any()
    assert graph.has_stress.tolist() == [False]
    assert torch.all(graph.energy == 0)
    assert torch.all(graph.forces == 0)
    assert torch.all(graph.stress == 0)


def test_stale_labels_are_masked() -> None:
    atoms = labelled(copper_slab())
    atoms.positions[0] += 0.1  # the stored results no longer describe the atoms
    graph = StructureGraph.from_atoms(atoms, 4.0)
    assert graph.has_energy.tolist() == [False]
    assert not graph.force_mask.any()
    assert graph.has_stress.tolist() == [False]


def test_free_energy_is_preferred() -> None:
    atoms = labelled(copper_slab(), free_energy=-1.5)
    assert StructureGraph.from_atoms(atoms, 4.0).energy.tolist() == [-1.5]
    graph = StructureGraph.from_atoms(atoms, 4.0, prefer_free_energy=False)
    assert graph.energy.tolist() == [-1.25]


def test_energy_is_used_without_free_energy() -> None:
    atoms = labelled(copper_slab())
    assert StructureGraph.from_atoms(atoms, 4.0).energy.tolist() == [-1.25]


def test_forces_on_fixed_atoms_are_the_raw_ones() -> None:
    atoms = copper_slab()
    atoms.set_constraint(FixAtoms(indices=[0, 1, 2]))
    atoms = labelled(atoms)
    raw = atoms.calc.results["forces"]
    assert np.all(atoms.get_forces()[:3] == 0)  # ASE applies the constraint
    graph = StructureGraph.from_atoms(atoms, 4.0)
    assert torch.equal(graph.forces, torch.as_tensor(raw))
    assert graph.force_mask.all()


def test_reading_labels_leaves_the_calculator_unchanged() -> None:
    # A live calculator's get_property empties its results when the atoms have
    # moved; building a graph must not do that to the user's calculator.
    atoms = argon_crystal()
    atoms.calc = LennardJones(sigma=3.4, epsilon=0.0104, rc=10.2)
    atoms.get_potential_energy()
    stored = sorted(atoms.calc.results)
    atoms.positions[0] += 0.1
    graph = StructureGraph.from_atoms(atoms, 10.2)
    assert graph.has_energy.tolist() == [False]
    assert sorted(atoms.calc.results) == stored
