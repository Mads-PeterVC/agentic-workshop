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

from tests.vo_structures import (
    ETA,
    ETA_ATOMIC,
    RTOL_IDENTITY,
    atomic,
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
