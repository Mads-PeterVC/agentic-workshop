"""Criterion 16: the ASE calculator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError

from gpmlip import (
    RBF,
    AtomicUnits,
    CompositionMean,
    ExactInference,
    GlobalUnits,
    GPCalculator,
    GPModel,
    Noise,
    PerAtom,
    PerStructure,
    Scale,
    SpeciesKernel,
    valle_oganov_blocks,
)
from tests.gp_structures import (
    batch_of,
    cuau_cells,
    cuau_featurizer,
    lj_clusters,
    lj_featurizer,
)

RTOL = 1e-12


def prop(calc: object, name: str, atoms: Atoms) -> Any:
    assert isinstance(calc, GPCalculator)
    # ASE's Calculator is unannotated.
    return calc.get_property(name, atoms)  # type: ignore[no-untyped-call]


def close(a: object, b: object) -> bool:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return x.shape == y.shape and bool(
        np.max(np.abs(x - y), initial=0.0) <= RTOL * max(np.max(np.abs(y)), 1e-300)
    )


def test_calculator_matches_posterior() -> None:
    fz = cuau_featurizer()
    kernel = SpeciesKernel(RBF(blocks=valle_oganov_blocks(fz)), fz.species)
    model = GPModel(
        fz, AtomicUnits(), kernel, CompositionMean(fz.species), Noise(PerAtom())
    )
    train = batch_of(cuau_cells(24, seed=5), fz.cutoff)
    posterior = ExactInference().fit(model, train, optimize=False)

    atoms = cuau_cells(1, seed=12)[0]
    atoms.calc = None
    expected = posterior.predict(
        batch_of([atoms], fz.cutoff),
        stress=True,
        energy_std_gradient=True,
        forces_covariance=True,
    )
    calc = GPCalculator(posterior, energy_std_gradient=True, forces_covariance=True)
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    assert close(energy, expected["energy"][0])
    assert close(prop(calc, "free_energy", atoms), energy)
    assert close(atoms.get_forces(), expected["forces"])
    assert close(atoms.get_stress(voigt=False), expected["stress"][0])
    assert close(prop(calc, "energy_std", atoms), expected["energy_std"][0])
    for key in ("energy_std_gradient", "forces_covariance", "forces_std"):
        assert close(prop(calc, key, atoms), expected[key]), key


def test_calculator_without_switches_omits_them() -> None:
    fz = lj_featurizer()
    model = GPModel(fz, GlobalUnits(), Scale(RBF()), noise=Noise(PerStructure()))
    train = batch_of(lj_clusters(12, seed=3), fz.cutoff)
    posterior = ExactInference().fit(model, train, optimize=False)
    atoms = lj_clusters(1, seed=4)[0]
    atoms.calc = GPCalculator(posterior)
    atoms.get_potential_energy()
    for key in ("energy_std_gradient", "forces_covariance", "forces_std"):
        with pytest.raises(PropertyNotImplementedError):
            prop(atoms.calc, key, atoms)


def test_no_stress_without_full_periodicity() -> None:
    fz = lj_featurizer()
    model = GPModel(fz, GlobalUnits(), Scale(RBF()), noise=Noise(PerStructure()))
    train = batch_of(lj_clusters(12, seed=3), fz.cutoff)
    posterior = ExactInference().fit(model, train, optimize=False)
    atoms = lj_clusters(1, seed=4)[0]  # a cluster in a 20 Å box
    atoms.calc = GPCalculator(posterior)
    atoms.get_forces()
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()
