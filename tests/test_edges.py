"""Milestone 0, acceptance criteria 1-3: neighbour list, edge structure, errors.

docs/theory/00_formulation.qmd, "Invariants and checks".
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from gpmlip import (
    StructureGraph,
    build_edges,
    check_cutoff,
    edge_vectors,
    energy_and_derivatives,
    lennard_jones,
)
from tests.structures import (
    NEIGHBOUR_CASES,
    Case,
    ase_edges,
    away_from_cutoff,
    benzene,
    copper_slab_zero_c,
    gpmlip_edges,
    single_batch,
)

CASE_IDS = [case.name for case in NEIGHBOUR_CASES]

# Criterion 1: the neighbour list equals ASE's.


@pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=CASE_IDS)
def test_edges_match_ase(case: Case) -> None:
    atoms = case.build()
    ours = away_from_cutoff(gpmlip_edges(atoms, case.cutoff), case.cutoff)
    reference = away_from_cutoff(ase_edges(atoms, case.cutoff), case.cutoff)
    assert ours == reference


def finite(low: float, high: float) -> st.SearchStrategy[float]:
    return st.floats(low, high, allow_nan=False, allow_infinity=False)


@st.composite
def random_structures(draw: st.DrawFn) -> tuple[Atoms, float]:
    """Random positions in random, possibly partly periodic, cells."""
    n_atoms = draw(st.integers(1, 6))
    diagonal = draw(st.lists(finite(2.5, 6.0), min_size=3, max_size=3))
    tilt = draw(st.lists(finite(-1.0, 1.0), min_size=9, max_size=9))
    cell = np.diag(diagonal) + np.array(tilt).reshape(3, 3) * (1 - np.eye(3))
    fractional = draw(
        st.lists(finite(-0.5, 1.5), min_size=3 * n_atoms, max_size=3 * n_atoms)
    )
    pbc = draw(st.lists(st.booleans(), min_size=3, max_size=3))
    cutoff = draw(finite(1.0, 4.5))
    positions = np.array(fractional).reshape(n_atoms, 3) @ cell
    atoms = Atoms(f"H{n_atoms}", positions=positions, cell=cell, pbc=pbc)
    # Near-coincident atoms are an error by design, tested separately.
    assume(len(neighbor_list("i", atoms, 0.3)) == 0)
    return atoms, cutoff


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(random_structures())
def test_edges_match_ase_random(structure: tuple[Atoms, float]) -> None:
    atoms, cutoff = structure
    ours = away_from_cutoff(gpmlip_edges(atoms, cutoff), cutoff)
    reference = away_from_cutoff(ase_edges(atoms, cutoff), cutoff)
    assert ours == reference


# Criterion 2: edge structure.


@pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=CASE_IDS)
def test_edge_list_is_symmetric(case: Case) -> None:
    edges = set(gpmlip_edges(case.build(), case.cutoff))
    reversed_edges = {(j, i, (-s[0], -s[1], -s[2])) for i, j, s in edges}
    assert edges == reversed_edges


@pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=CASE_IDS)
def test_edges_sorted_by_centre(case: Case) -> None:
    graph = StructureGraph.from_atoms(case.build(), case.cutoff)
    centres = graph.edge_index[0]
    assert torch.all(centres[1:] >= centres[:-1])


@pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=CASE_IDS)
def test_shifts_zero_along_nonperiodic_directions(case: Case) -> None:
    atoms = case.build()
    graph = StructureGraph.from_atoms(atoms, case.cutoff)
    nonperiodic = torch.as_tensor(~atoms.pbc)
    assert torch.all(graph.shifts[:, nonperiodic] == 0)


@pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=CASE_IDS)
def test_edges_strictly_inside_cutoff(case: Case) -> None:
    lengths = gpmlip_edges(case.build(), case.cutoff).values()
    assert all(d < case.cutoff for d in lengths)


def test_pair_at_exactly_the_cutoff_is_dropped() -> None:
    # Simple cubic, a = 2 Å: the 12 second neighbours are at exactly 2*sqrt(2).
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=2.0 * np.eye(3), pbc=True)
    cutoff = 2 * np.sqrt(2)
    lengths = list(gpmlip_edges(atoms, cutoff).values())
    assert len(lengths) == 6
    assert all(d < cutoff for d in lengths)


# Criterion 3: errors.


def test_coincident_atoms_raise() -> None:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError):
        StructureGraph.from_atoms(atoms, 3.0)
    with pytest.raises(ValueError):
        build_edges(atoms.positions, atoms.cell.array, atoms.pbc, 3.0)


def test_atom_on_periodic_image_of_another_raises() -> None:
    cell = 3.0 * np.eye(3)
    atoms = Atoms("H2", positions=[[0, 0, 0], [3.0, 0, 0]], cell=cell, pbc=True)
    with pytest.raises(ValueError):
        StructureGraph.from_atoms(atoms, 2.0)


def test_zero_periodic_cell_vector_raises() -> None:
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]], pbc=True)  # zero cell
    with pytest.raises(ValueError):
        StructureGraph.from_atoms(atoms, 3.0)


def test_ill_conditioned_periodic_cell_raises() -> None:
    cell = np.array([[3.0, 0.0, 0.0], [3.0, 0.0, 1e-9], [0.0, 0.0, 3.0]])
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=cell, pbc=True)
    with pytest.raises(ValueError):
        StructureGraph.from_atoms(atoms, 2.0)


def test_consumer_rejects_shorter_graph_cutoff() -> None:
    batch = single_batch(StructureGraph.from_atoms(benzene(), 3.0))
    check_cutoff(batch, 3.0)
    check_cutoff(batch, 2.5)
    with pytest.raises(ValueError):
        check_cutoff(batch, 3.5)
    with pytest.raises(ValueError):
        lennard_jones(batch, batch.pos, batch.cell, sigma=1.0, epsilon=1.0, r_cut=3.5)


@pytest.mark.parametrize("build", [benzene, copper_slab_zero_c])
def test_stress_of_singular_cell_raises(build: Callable[[], Atoms]) -> None:
    batch = single_batch(StructureGraph.from_atoms(build(), 3.0))
    energy = partial(lennard_jones, sigma=2.0, epsilon=0.01, r_cut=3.0)
    with pytest.raises(ValueError):
        energy_and_derivatives(energy, batch, forces=True, stress=True)


def test_edge_vectors_shape() -> None:
    batch = single_batch(StructureGraph.from_atoms(benzene(), 3.0))
    assert edge_vectors(batch, batch.pos, batch.cell).shape == (
        batch.edge_index.shape[1],
        3,
    )
