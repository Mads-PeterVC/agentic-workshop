"""Criterion 5: the features are continuous across both cutoffs."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms

from tests.vo_structures import R_ANGULAR, A, atomic, featurizer, global_

FLOOR = 1e-15  # rounding, relative to the largest feature value


def change_across(build: object, at: float, step: float) -> float:
    """Largest change of the atomic and global features from at - step to at + step."""
    assert callable(build)
    fz = featurizer(species=(A,))
    inside, outside = build(at - step), build(at + step)
    return max(
        float((atomic(fz, inside) - atomic(fz, outside)).abs().max()),
        float((global_(fz, inside) - global_(fz, outside)).abs().max()),
    )


def falls_linearly(build: object, at: float, steps: list[float]) -> None:
    fz = featurizer(species=(A,))
    assert callable(build)
    scale = float(atomic(fz, build(at)).abs().max())
    changes = [change_across(build, at, h) for h in steps]
    assert changes[0] > 0
    for h, c in zip(steps[1:], changes[1:], strict=True):
        assert c <= 2 * (h / steps[0]) * changes[0] + FLOOR * scale


def dimer(r: float) -> Atoms:
    return Atoms(
        numbers=[A, A],
        positions=[[3.0, 10.0, 10.0], [3.0 + r, 10.0, 10.0]],
        cell=[20.0] * 3,
    )


def triplet(r: float) -> Atoms:
    """Atom 0 with one neighbour at 2.5 Å and one at r, 1.3 rad apart."""
    centre = np.array([8.0, 8.0, 8.0])
    positions = [
        centre,
        centre + [2.5, 0.0, 0.0],
        centre + r * np.array([np.cos(1.3), np.sin(1.3), 0.0]),
    ]
    return Atoms(numbers=[A, A, A], positions=positions, cell=[20.0] * 3)


def test_radial_cutoff() -> None:
    fz = featurizer(species=(A,))
    falls_linearly(dimer, fz.cutoff, [1e-3, 1e-5, 1e-7])


def test_angular_cutoff() -> None:
    falls_linearly(triplet, R_ANGULAR, [1e-2, 1e-3, 1e-4])


@pytest.mark.parametrize("r", [6.5, 6.799])
def test_pairs_beyond_the_radial_range_still_count(r: float) -> None:
    """A pair between r_r and r_r + n_σσ_r puts its tail into the last bins."""
    fz = featurizer(species=(A,))
    assert float(atomic(fz, dimer(r))[0].abs().max()) > 0
    assert torch.all(atomic(fz, dimer(fz.cutoff + 1e-9)) == 0)
