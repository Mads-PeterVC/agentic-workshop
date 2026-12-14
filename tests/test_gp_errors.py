"""Criterion 15: errors.

Every start of the optimizer failing is tested in test_optimization.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator

from gpmlip import (
    RBF,
    AtomicUnits,
    CompositionMean,
    ExactInference,
    ExactPosterior,
    GlobalUnits,
    GPModel,
    Noise,
    NormalizedDot,
    PerAtom,
    PerStructure,
    Scale,
    SpeciesKernel,
    ZeroMean,
    valle_oganov_blocks,
)
from tests.gp_structures import (
    AU,
    CU,
    ar_crystals,
    batch_of,
    cuau_cells,
    cuau_featurizer,
    lj_clusters,
    lj_featurizer,
    unlabelled,
)


def global_model() -> GPModel:
    return GPModel(
        lj_featurizer(), GlobalUnits(), Scale(RBF()), noise=Noise(PerStructure())
    )


def fit_global(atoms: list[Atoms]) -> ExactPosterior:
    batch = batch_of(atoms, lj_featurizer().cutoff)
    return ExactInference().fit(global_model(), batch, optimize=False)


def check_prediction_raises(posterior: ExactPosterior, atoms: list[Atoms]) -> None:
    batch = batch_of(atoms, lj_featurizer().cutoff)
    with pytest.raises(ValueError):
        posterior.predict(batch)
    with pytest.raises(ValueError):
        posterior(batch, batch.pos, batch.cell)


def test_global_units_need_one_size() -> None:
    mixed = lj_clusters(6, seed=3) + lj_clusters(6, seed=4, n_atoms=8)
    with pytest.raises(ValueError):
        fit_global(mixed)


def test_global_units_need_one_box_for_clusters() -> None:
    mixed = lj_clusters(6, seed=3) + lj_clusters(6, seed=4, box=21.0)
    with pytest.raises(ValueError):
        fit_global(mixed)


def test_global_prediction_checks_size_and_box() -> None:
    posterior = fit_global(lj_clusters(12, seed=3))
    posterior.predict(batch_of(lj_clusters(2, seed=4), lj_featurizer().cutoff))
    check_prediction_raises(posterior, lj_clusters(2, seed=4, n_atoms=8))
    check_prediction_raises(posterior, lj_clusters(2, seed=4, box=21.0))


def test_global_prediction_of_a_cluster_after_crystals() -> None:
    posterior = fit_global(ar_crystals(12, seed=9))
    cluster = lj_clusters(1, seed=4, n_atoms=4)
    check_prediction_raises(posterior, cluster)


def test_species_kernel_rejects_global_units() -> None:
    fz = lj_featurizer()
    batch = batch_of(lj_clusters(12, seed=3), fz.cutoff)
    with pytest.raises(ValueError):
        kernel = SpeciesKernel(RBF(), fz.species)
        model = GPModel(fz, GlobalUnits(), kernel, noise=Noise(PerStructure()))
        ExactInference().fit(model, batch, optimize=False)


def atomic_features() -> tuple[torch.Tensor, torch.Tensor]:
    fz = cuau_featurizer()
    batch = batch_of(cuau_cells(2, seed=11), fz.cutoff)
    return fz(batch, batch.pos, batch.cell).detach(), batch.numbers


@pytest.mark.parametrize("gap", ["gap", "overlap", "short"])
def test_rbf_blocks_must_partition(gap: str) -> None:
    x, z = atomic_features()
    d = x.shape[1]
    blocks = {
        "gap": [slice(0, 10), slice(11, d)],
        "overlap": [slice(0, 10), slice(9, d)],
        "short": [slice(0, 10), slice(10, d - 1)],
    }[gap]
    with pytest.raises(ValueError):
        RBF(blocks=blocks, lengthscale=1.0)(x, z, x, z)


def test_normalized_dot_rejects_zero_norm() -> None:
    x, z = atomic_features()
    x = x.clone()
    x[3] = 0.0
    with pytest.raises(ValueError):
        NormalizedDot(2)(x, z, x, z)


def fixed_composition(n_au: int, seed: int) -> Atoms:
    """An 8-atom fcc Cu–Au cell with n_au gold atoms, rattled, EMT energy."""
    rng = np.random.default_rng(seed)
    atoms: Atoms = bulk("Cu", "fcc", a=3.85, cubic=True).repeat((2, 1, 1))
    numbers = np.full(8, CU)
    numbers[rng.permutation(8)[:n_au]] = AU
    atoms.numbers = numbers
    atoms.positions += rng.normal(scale=0.1, size=(8, 3))
    atoms.wrap()
    atoms.calc = EMT()
    energy = float(atoms.get_potential_energy())
    atoms.calc = SinglePointCalculator(atoms, energy=energy)
    return atoms


def atomic_model() -> GPModel:
    fz = cuau_featurizer()
    kernel = SpeciesKernel(RBF(blocks=valle_oganov_blocks(fz)), fz.species)
    return GPModel(
        fz, AtomicUnits(), kernel, CompositionMean(fz.species), Noise(PerAtom())
    )


def test_composition_outside_training_span() -> None:
    fz = cuau_featurizer()
    train = batch_of([fixed_composition(4, seed) for seed in range(8)], fz.cutoff)
    posterior = ExactInference().fit(atomic_model(), train, optimize=False)
    half = bulk("Cu", "fcc", a=3.85, cubic=True)
    half.numbers = [CU, AU, CU, AU]  # Cu2Au2: in the span of Cu4Au4
    posterior.predict(batch_of([half], fz.cutoff))
    outside = batch_of([fixed_composition(3, 100)], fz.cutoff)  # Cu5Au3
    with pytest.raises(ValueError):
        posterior.predict(outside)


def test_species_absent_from_training() -> None:
    fz = cuau_featurizer()
    train = batch_of([fixed_composition(0, seed) for seed in range(8)], fz.cutoff)
    posterior = ExactInference().fit(atomic_model(), train, optimize=False)
    with pytest.raises(ValueError):
        posterior.predict(batch_of([fixed_composition(2, 100)], fz.cutoff))


def test_fewer_than_two_labelled_structures() -> None:
    fz = cuau_featurizer()
    cells = cuau_cells(4, seed=5)
    batch = batch_of([cells[0]] + [unlabelled(a) for a in cells[1:]], fz.cutoff)
    with pytest.raises(ValueError):
        ExactInference().fit(atomic_model(), batch, optimize=False)


def test_zero_residual_auto_scales() -> None:
    model = global_model()
    atoms = lj_clusters(3, seed=3)
    for structure in atoms:
        structure.calc = SinglePointCalculator(structure, energy=0.0)
    train = batch_of(atoms, model.featurizer.cutoff)
    posterior = ExactInference().fit(model, train, optimize=False)
    assert torch.isfinite(ExactInference().log_marginal_likelihood(model, train))
    result = posterior.predict(train)
    assert torch.count_nonzero(result["energy"]) == 0
    assert torch.count_nonzero(result["forces"]) == 0


def test_nonzero_constant_residual_uses_fallback_scale() -> None:
    model = global_model()
    model.mean = ZeroMean()
    structure = lj_clusters(1, seed=3)[0]
    structure.calc = SinglePointCalculator(structure, energy=0.1)
    train = batch_of([structure] * 3, model.featurizer.cutoff)
    posterior = ExactInference().fit(model, train, optimize=False)
    assert torch.isfinite(ExactInference().log_marginal_likelihood(model, train))
    assert torch.all(posterior.noise_variance(train) > 0)


def test_fitted_model_state_round_trip() -> None:
    source = global_model()
    train = batch_of(lj_clusters(3, seed=3), source.featurizer.cutoff)
    inference = ExactInference()
    posterior = inference.fit(source, train, optimize=False)
    checkpoint = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    restored = global_model()
    restored.load_state_dict(checkpoint)
    torch.testing.assert_close(
        inference.log_marginal_likelihood(restored, train),
        inference.log_marginal_likelihood(source, train),
    )
    testing = batch_of(lj_clusters(2, seed=4), source.featurizer.cutoff)
    torch.testing.assert_close(
        restored.mean(testing, testing.pos, testing.cell),
        source.mean(testing, testing.pos, testing.cell),
    )
    restored_posterior = inference.fit(restored, train, optimize=False)
    torch.testing.assert_close(
        restored_posterior.predict(testing), posterior.predict(testing)
    )
