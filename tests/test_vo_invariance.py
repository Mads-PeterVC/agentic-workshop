"""Criterion 4: invariance of the atomic and global fingerprints.

Also criterion 9's small cell, in which triplets contain images of the centre.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

from tests.structures import rotation
from tests.vo_structures import (
    RTOL_INVARIANCE,
    A,
    atomic,
    cluster,
    cscl,
    featurizer,
    global_,
    slab,
    triclinic_pair,
)

STRUCTURES = {
    "cscl": lambda: cscl(1),
    "triclinic": lambda: triclinic_pair(1),
    "cluster": lambda: cluster(1),
    "slab": lambda: slab(1),
}
PERIODIC = ["cscl", "triclinic"]


def assert_close(x: torch.Tensor, y: torch.Tensor) -> None:
    scale = float(x.abs().max())
    assert scale > 0
    torch.testing.assert_close(x, y, rtol=0, atol=RTOL_INVARIANCE * scale)


def translated(atoms: Atoms) -> Atoms:
    atoms = atoms.copy()
    atoms.translate([0.37, -1.21, 0.88])
    return atoms


def rotated(atoms: Atoms, seed: int = 3) -> Atoms:
    q = rotation(seed)
    atoms = atoms.copy()
    atoms.set_cell(atoms.cell.array @ q.T, scale_atoms=False)
    atoms.positions = atoms.positions @ q.T
    return atoms


def permutation(n: int) -> np.ndarray:
    return np.random.default_rng(7).permutation(n)


@pytest.mark.parametrize("name", STRUCTURES)
@pytest.mark.parametrize("transform", [translated, rotated])
def test_atomic_features_invariant(name: str, transform: object) -> None:
    atoms = STRUCTURES[name]()
    fz = featurizer()
    assert callable(transform)
    assert_close(atomic(fz, atoms), atomic(fz, transform(atoms)))


@pytest.mark.parametrize("name", STRUCTURES)
@pytest.mark.parametrize("transform", [translated, rotated])
def test_global_features_invariant(name: str, transform: object) -> None:
    atoms = STRUCTURES[name]()
    fz = featurizer()
    assert callable(transform)
    assert_close(global_(fz, atoms), global_(fz, transform(atoms)))


@pytest.mark.parametrize("name", STRUCTURES)
def test_permutation(name: str) -> None:
    atoms = STRUCTURES[name]()
    order = permutation(len(atoms))
    fz = featurizer()
    assert_close(atomic(fz, atoms)[order], atomic(fz, atoms[order]))
    assert_close(global_(fz, atoms), global_(fz, atoms[order]))


@pytest.mark.parametrize("name", PERIODIC)
def test_lattice_translation_of_one_atom(name: str) -> None:
    atoms = STRUCTURES[name]()
    moved = atoms.copy()
    moved.positions[1] += atoms.cell.array[0] - 2 * atoms.cell.array[2]
    fz = featurizer()
    assert_close(atomic(fz, atoms), atomic(fz, moved))


@pytest.mark.parametrize("name", PERIODIC)
def test_supercell(name: str) -> None:
    atoms = STRUCTURES[name]()
    n = 2
    supercell = atoms.repeat((n, 1, 1))
    fz = featurizer()

    # Atomic features of the supercell are those of the cell, repeated.
    assert_close(atomic(fz, atoms).repeat(n, 1), atomic(fz, supercell))

    # Global radial part is intensive; the angular part falls by n.
    ours, theirs = global_(fz, atoms), global_(fz, supercell)
    for s in fz.global_radial_slices.values():
        torch.testing.assert_close(
            theirs[s], ours[s], rtol=0, atol=RTOL_INVARIANCE * float(ours.abs().max())
        )
    for s in fz.global_angular_slices.values():
        torch.testing.assert_close(
            theirs[s],
            ours[s] / n,
            rtol=0,
            atol=RTOL_INVARIANCE * float(ours.abs().max()),
        )


def test_small_cell_with_self_images() -> None:
    """A one-atom cell: every triplet contains images of the centre atom."""
    atoms: Atoms = bulk("Cu", "fcc", a=3.61)
    atoms.numbers[:] = A
    fz = featurizer(species=(A,))
    assert_close(atomic(fz, atoms), atomic(fz, rotated(translated(atoms))))
    assert_close(atomic(fz, atoms).repeat(8, 1), atomic(fz, atoms.repeat((2, 2, 2))))
