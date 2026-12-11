"""Test structures and reference helpers for the milestone 0 acceptance tests.

References come from ASE, never from gpmlip. See
docs/theory/00_formulation.qmd, "Invariants and checks".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from ase import Atoms
from ase.build import bulk, fcc111, molecule
from ase.cluster import Icosahedron
from ase.neighborlist import neighbor_list
from torch_geometric.data import Batch

from gpmlip import StructureGraph, edge_vectors

# Comparisons with ASE leave out pairs this close to a cutoff: ASE keeps pairs
# at exactly the cutoff and gpmlip drops them (theory post, A2).
BOUNDARY_MARGIN = 1e-9  # Å

# Argon Lennard-Jones parameters, fixed by the theory post's tolerances.
AR_SIGMA = 3.4  # Å
AR_EPSILON = 0.0104  # eV
AR_R_CUT = 3 * AR_SIGMA  # Å
AR_LATTICE = 5.26  # Å, fcc argon

Edge = tuple[int, int, tuple[int, int, int]]


@dataclass(frozen=True)
class Case:
    """A test structure and the cutoff it is tested with."""

    name: str
    build: Callable[[], Atoms]
    cutoff: float


def benzene() -> Atoms:
    atoms: Atoms = molecule("C6H6")  # zero cell, no periodicity
    return atoms


def copper_primitive() -> Atoms:
    atoms: Atoms = bulk("Cu", "fcc", a=3.6)  # lattice vectors 2.55 Å: self-images
    return atoms


def copper_slab() -> Atoms:
    atoms: Atoms = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)  # periodic in x, y
    return atoms


def copper_slab_zero_c() -> Atoms:
    atoms: Atoms = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)
    cell = atoms.cell.array.copy()
    cell[2] = 0.0
    atoms.set_cell(cell)
    return atoms


def copper_wire() -> Atoms:
    positions = [[2.5 * k, 0.1 * k, -0.05 * k] for k in range(4)]
    cell = [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    return Atoms("Cu4", positions=positions, cell=cell, pbc=[True, False, False])


def triclinic() -> Atoms:
    cell = np.array([[4.0, 0.0, 0.0], [1.3, 3.8, 0.0], [0.6, 1.1, 4.4]])
    fractional = np.random.default_rng(0).random((5, 3))
    return Atoms("Si5", positions=fractional @ cell, cell=cell, pbc=True)


def copper_outside_cell() -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    a = atoms.cell.array
    atoms.positions[0] += 7 * a[0] - 3 * a[1]
    atoms.positions[2] -= 5 * a[2]
    return atoms


NEIGHBOUR_CASES = [
    Case("benzene", benzene, 3.0),
    Case("copper_primitive", copper_primitive, 6.0),
    Case("copper_slab", copper_slab, 4.0),
    Case("copper_slab_zero_c", copper_slab_zero_c, 4.0),
    Case("copper_wire", copper_wire, 4.6),
    Case("triclinic", triclinic, 5.0),
    Case("copper_outside_cell", copper_outside_cell, 5.0),
]


def argon_cluster() -> Atoms:
    atoms: Atoms = Icosahedron("Ar", noshells=2, latticeconstant=AR_LATTICE)
    atoms.rattle(stdev=0.03, seed=1)
    return atoms


def argon_crystal() -> Atoms:
    return bulk("Ar", "fcc", a=AR_LATTICE)  # perfect: forces zero by symmetry


def argon_crystal_rattled() -> Atoms:
    atoms = bulk("Ar", "fcc", a=AR_LATTICE, cubic=True)
    atoms.rattle(stdev=0.03, seed=2)
    return atoms


def argon_slab() -> Atoms:
    atoms: Atoms = fcc111("Ar", size=(2, 2, 3), a=AR_LATTICE, vacuum=8.0)
    atoms.rattle(stdev=0.03, seed=3)
    return atoms


# (name, builder, whether stress is defined: the cell is non-singular)
ARGON_CASES = [
    ("argon_cluster", argon_cluster, False),
    ("argon_crystal", argon_crystal, True),
    ("argon_crystal_rattled", argon_crystal_rattled, True),
    ("argon_slab", argon_slab, True),
]


def single_batch(graph: StructureGraph) -> Batch:
    return Batch.from_data_list([graph])


def gpmlip_edges(atoms: Atoms, cutoff: float) -> dict[Edge, float]:
    """gpmlip's edges of `atoms` and their lengths, keyed by (i, j, S)."""
    graph = StructureGraph.from_atoms(atoms, cutoff)
    batch = single_batch(graph)
    lengths = edge_vectors(batch, batch.pos, batch.cell).norm(dim=1)
    i, j = batch.edge_index.tolist()
    shifts = [tuple(s) for s in batch.shifts.tolist()]
    return {
        (a, b, (s[0], s[1], s[2])): float(d)
        for a, b, s, d in zip(i, j, shifts, lengths.tolist(), strict=True)
    }


def ase_edges(atoms: Atoms, cutoff: float) -> dict[Edge, float]:
    """ASE's edges of `atoms` and their lengths, keyed by (i, j, S)."""
    i, j, shifts, d = neighbor_list("ijSd", atoms, cutoff)
    return {
        (int(a), int(b), (int(s[0]), int(s[1]), int(s[2]))): float(r)
        for a, b, s, r in zip(i, j, shifts, d, strict=True)
    }


def away_from_cutoff(edges: dict[Edge, float], cutoff: float) -> set[Edge]:
    """The edges whose length is not within BOUNDARY_MARGIN of `cutoff`."""
    return {e for e, d in edges.items() if abs(d - cutoff) > BOUNDARY_MARGIN}


def distance_to_cutoff(atoms: Atoms, cutoff: float) -> float:
    """Smallest |d - cutoff| over all pairs, from ASE, for preconditions."""
    d = neighbor_list("d", atoms, cutoff + 1.0)
    return float(np.min(np.abs(d - cutoff))) if len(d) else np.inf


def shortest_distance(atoms: Atoms) -> float:
    """Shortest interatomic distance, periodic images included, from ASE."""
    d = neighbor_list("d", atoms, 6.0)
    return float(d.min())


def rotation(seed: int) -> npt.NDArray[np.float64]:
    """A random proper rotation matrix."""
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return np.asarray(q, dtype=np.float64)


def as_tensor(x: npt.ArrayLike) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)
