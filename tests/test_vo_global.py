"""Criterion 2: the global fingerprint is the linear map of @eq-global.

The expected global features are assembled here from gpmlip's atomic features
summed per centre species, with the normalizations of the theory post.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from ase import Atoms

from gpmlip import ValleOganov
from tests.vo_structures import (
    ETA,
    ETA_ATOMIC,
    RTOL_IDENTITY,
    RTOL_INVARIANCE,
    A,
    B,
    atomic,
    batch_of,
    cluster,
    cscl,
    featurizer,
    global_,
    max_abs,
    slab,
    triclinic_pair,
)

STRUCTURES = {
    "cscl": lambda: cscl(0),
    "triclinic": lambda: triclinic_pair(0),
    "cluster": lambda: cluster(0),
    "slab": lambda: slab(0),
}


def expected_global(atoms: Atoms) -> np.ndarray:
    fz = featurizer()
    a = atomic(fz, atoms).numpy()
    numbers = atoms.numbers
    n = len(atoms)
    volume = abs(np.linalg.det(atoms.cell.array))
    sums = {z: a[numbers == z].sum(axis=0) for z in fz.species}

    out = np.zeros(fz.dim_global)
    for p, q in itertools.combinations_with_replacement(fz.species, 2):
        block = sums[p][fz.radial_slices[q]].copy()
        if p != q:
            block += sums[q][fz.radial_slices[p]]
        out[fz.global_radial_slices[(p, q)]] = volume / n**2 * block
    for centre in fz.species:
        for p, q in itertools.combinations_with_replacement(fz.species, 2):
            angular = sums[centre][fz.angular_slices[(p, q)]] / ETA_ATOMIC
            out[fz.global_angular_slices[(centre, p, q)]] = (
                ETA * volume / n**3 * angular
            )
    return out


@pytest.mark.parametrize("name", STRUCTURES)
def test_global_from_atomic(name: str) -> None:
    atoms = STRUCTURES[name]()
    ours = global_(featurizer(), atoms).numpy()
    expected = expected_global(atoms)
    assert max_abs(expected) > 0
    np.testing.assert_allclose(
        ours, expected, rtol=0, atol=RTOL_IDENTITY * max_abs(expected)
    )


def test_global_features_are_float64() -> None:
    assert global_(featurizer(), cscl(0)).dtype == torch.float64


def test_global_features_use_the_cell_passed_in() -> None:
    """A strained cell passed explicitly gives the strained structure's features.

    Stress depends on this: V must come from the cell argument (review B8).
    """
    atoms = cscl(0)
    fz = featurizer()
    strain = np.array([[0.02, 0.01, 0.0], [0.01, -0.015, 0.005], [0.0, 0.005, 0.01]])
    deformation = np.eye(3) + strain
    deformed = atoms.copy()
    deformed.set_cell(atoms.cell.array @ deformation, scale_atoms=False)
    deformed.positions = atoms.positions @ deformation

    # Built with a longer cutoff, so that pairs the strain brings inside the
    # featurizer's cutoff are already edges; the featurizer ignores the rest.
    batch = batch_of([atoms], fz.cutoff + 0.5)
    d = torch.as_tensor(deformation)
    passed = fz.global_features(batch, batch.pos @ d, batch.cell @ d).detach()[0]
    expected = global_(fz, deformed)
    scale = float(expected.abs().max())
    torch.testing.assert_close(passed, expected, rtol=0, atol=RTOL_INVARIANCE * scale)


def test_eta_atomic_weights_only_the_atomic_angular_part() -> None:
    atoms = cluster(0)
    plain, weighted = featurizer(), ValleOganov((A, B), eta_atomic=2.5)
    a, w = atomic(plain, atoms), atomic(weighted, atoms)
    for s in plain.radial_slices.values():
        assert torch.equal(w[:, s], a[:, s])
    for s in plain.angular_slices.values():
        torch.testing.assert_close(w[:, s], 2.5 * a[:, s], rtol=1e-15, atol=0)
    assert float(a[:, plain.angular_slices[(A, A)]].abs().max()) > 0
    torch.testing.assert_close(
        global_(weighted, atoms), global_(plain, atoms), rtol=RTOL_IDENTITY, atol=0
    )
