"""Milestone 0, acceptance criterion 9: geometric invariance.

docs/theory/00_formulation.qmd, "Invariants and checks" and "Tolerances".
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from tests.structures import (
    NEIGHBOUR_CASES,
    Case,
    away_from_cutoff,
    distance_to_cutoff,
    gpmlip_edges,
    rotation,
)

CASE_IDS = [case.name for case in NEIGHBOUR_CASES]
RELATIVE_ROUNDING = 1e-13  # times the largest |r_i| (theory post, Tolerances)
MIN_MARGIN = 1e-6  # Å; pairs this close to the cutoff could change edge sets


def rigidly_moved(atoms: Atoms, seed: int) -> Atoms:
    """`atoms` rotated (with its cell) and translated."""
    r = rotation(seed)
    moved: Atoms = atoms.copy()
    moved.set_cell(atoms.cell.array @ r.T)
    moved.positions = atoms.positions @ r.T + np.array([0.3, -1.2, 2.5])
    return moved


def tolerance(*structures: Atoms) -> float:
    return RELATIVE_ROUNDING * max(float(np.abs(a.positions).max()) for a in structures)


@pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=CASE_IDS)
def test_edge_lengths_invariant_under_rigid_motion(case: Case) -> None:
    atoms = case.build()
    assert distance_to_cutoff(atoms, case.cutoff) > MIN_MARGIN
    moved = rigidly_moved(atoms, seed=4)
    before = gpmlip_edges(atoms, case.cutoff)
    after = gpmlip_edges(moved, case.cutoff)
    assert away_from_cutoff(before, case.cutoff) == away_from_cutoff(after, case.cutoff)
    tol = tolerance(atoms, moved)
    for edge, length in before.items():
        assert abs(after[edge] - length) <= tol


PERIODIC_CASES = [c for c in NEIGHBOUR_CASES if c.build().pbc[0]]


@pytest.mark.parametrize("case", PERIODIC_CASES, ids=[c.name for c in PERIODIC_CASES])
def test_pair_distances_invariant_under_lattice_translation(case: Case) -> None:
    atoms = case.build()
    assert distance_to_cutoff(atoms, case.cutoff) > MIN_MARGIN
    moved = atoms.copy()
    moved.positions[0] += atoms.cell.array[0]  # along a periodic direction
    before = sorted(gpmlip_edges(atoms, case.cutoff).values())
    after = sorted(gpmlip_edges(moved, case.cutoff).values())
    assert len(before) == len(after)
    np.testing.assert_allclose(after, before, rtol=0, atol=tolerance(atoms, moved))
