"""Criterion 6: autograd Jacobians equal central finite differences.

With respect to positions and to strain, for atomic and global features.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from tests.vo_structures import (
    KINK_MARGIN,
    R_ANGULAR,
    A,
    B,
    atomic,
    chain,
    cluster,
    cscl,
    fcc_cubic,
    fd_tolerance,
    featurizer,
    global_,
    jacobians,
    kink_free,
    kink_margin,
    slab,
    triclinic_pair,
    triplets,
)

STRUCTURES = {
    "cscl": lambda: kink_free(cscl),
    "triclinic": lambda: kink_free(triclinic_pair),
    "cluster": lambda: kink_free(cluster),
    "slab": lambda: kink_free(slab),
}


def check(
    atoms: Atoms, n_sigma: float = 4.0, species: tuple[int, ...] = (A, B)
) -> None:
    fz = featurizer(species=species, n_sigma=n_sigma)
    for global_features in (False, True):
        values = global_(fz, atoms) if global_features else atomic(fz, atoms)
        tolerance = fd_tolerance(values)
        for name, (auto, fd) in jacobians(fz, atoms, global_features).items():
            assert torch.isfinite(auto).all(), name
            error = float((auto - fd).abs().max())
            assert error <= tolerance, (
                f"{name}, global={global_features}: {error} > {tolerance}"
            )


@pytest.mark.parametrize("name", STRUCTURES)
def test_rattled_structures(name: str) -> None:
    atoms = STRUCTURES[name]()
    assert kink_margin(atoms) >= KINK_MARGIN
    check(atoms)


@pytest.mark.parametrize("build", [fcc_cubic, chain], ids=["fcc", "chain"])
def test_exactly_collinear_triplets(build: object) -> None:
    assert callable(build)
    atoms = build()
    atoms.numbers[:] = A
    assert len(atoms) > 1  # a one-atom cell has a trivially zero Jacobian
    assert any(abs(cos) == 1.0 for _, _, cos in triplets(atoms))
    assert kink_margin(atoms) >= KINK_MARGIN
    check(atoms, species=(A,))


coordinate = st.floats(
    min_value=0.0, max_value=4.0, allow_nan=False, allow_infinity=False
)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    positions=st.lists(
        st.tuples(coordinate, coordinate, coordinate), min_size=3, max_size=5
    ),
    species=st.lists(st.sampled_from([A, B]), min_size=5, max_size=5),
)
def test_random_clusters_smooth_variant(
    positions: list[tuple[float, float, float]], species: list[int]
) -> None:
    """With n_σ = 8 the truncation kinks are below rounding.

    The angular cutoff is only C¹ (f_c'' ≠ 0 at r_a), so pairs keep the same
    margin from r_a as the n_σ = 4 tests keep from kinks.
    """
    xyz = np.array(positions) + 6.0
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    pairs = d[np.triu_indices(len(xyz), 1)]
    assume(np.min(pairs) >= 1.2)
    assume(np.min(np.abs(pairs - R_ANGULAR)) >= KINK_MARGIN)
    atoms = Atoms(
        numbers=species[: len(xyz)], positions=xyz, cell=[16.0] * 3, pbc=False
    )
    check(atoms, n_sigma=8.0)
