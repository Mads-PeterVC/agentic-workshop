"""Criterion 3: normalization of the radial and angular smearing."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from tests.vo_structures import (
    BIN_WIDTH,
    ETA_ATOMIC,
    RTOL_IDENTITY,
    A,
    atomic,
    cutoff_function,
    featurizer,
)


def dimer(r: float) -> Atoms:
    return Atoms(
        numbers=[A, A],
        positions=[[5.0, 5.0, 5.0], [5.0 + r, 5.0, 5.0]],
        cell=[20.0] * 3,
    )


def triplet(theta: float, r1: float = 2.0, r2: float = 2.5) -> Atoms:
    """Atom 0 with neighbours at r1 along x and at r2 at angle θ from x."""
    centre = np.array([10.0, 10.0, 10.0])
    positions = [
        centre,
        centre + [r1, 0.0, 0.0],
        centre + r2 * np.array([np.cos(theta), np.sin(theta), 0.0]),
    ]
    return Atoms(numbers=[A, A, A], positions=positions, cell=[20.0] * 3)


@pytest.mark.parametrize("r", [0.81, 1.37, 3.0, 4.91, 5.19])
def test_radial_mass_of_a_pair(r: float) -> None:
    fz = featurizer(species=(A,))
    radial = atomic(fz, dimer(r))[0, fz.radial_slices[A]].numpy()
    expected = 1 / (4 * np.pi * r**2 * BIN_WIDTH)
    assert abs(radial.sum() - expected) <= RTOL_IDENTITY * expected


ANGLES = [0.0, 1e-3, 0.05, 0.4, 1.0, np.pi / 2, 2.2, 3.0, np.pi - 1e-3, np.pi]


@pytest.mark.parametrize("theta", ANGLES)
def test_angular_mass_of_a_triplet(theta: float) -> None:
    fz = featurizer(species=(A,))
    angular = atomic(fz, triplet(theta))[0, fz.angular_slices[(A, A)]].numpy()
    expected = ETA_ATOMIC * cutoff_function(2.0) * cutoff_function(2.5)
    assert abs(angular.sum() - expected) <= RTOL_IDENTITY * expected


@pytest.mark.parametrize("end", [0.0, np.pi])
def test_angular_weights_are_even_about_the_ends(end: float) -> None:
    """Even weights change quadratically when the angle leaves 0 or π."""
    fz = featurizer(species=(A,))
    block = fz.angular_slices[(A, A)]

    def change(step: float) -> float:
        theta = step if end == 0.0 else np.pi - step
        moved = atomic(fz, triplet(theta))[0, block]
        at_end = atomic(fz, triplet(end))[0, block]
        return float((moved - at_end).abs().max())

    large, small = change(1e-3), change(1e-4)
    assert large > 0
    assert small <= large / 50  # quadratic: 1/100; linear would give 1/10
