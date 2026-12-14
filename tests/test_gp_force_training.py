"""Dense reference and held-out validation for exact force training."""

from __future__ import annotations

from collections.abc import Callable

import torch
from ase.calculators.singlepoint import SinglePointCalculator
from torch_geometric.data import Batch

from gpmlip import (
    RBF,
    AtomicUnits,
    ExactInference,
    GPModel,
    Hyperparameter,
    Noise,
    OptimizationSettings,
    PerStructure,
    Scale,
    ZeroMean,
    energy_and_derivatives,
    lennard_jones,
)
from gpmlip._covariance import observation_cross_covariance
from gpmlip._observations import Observations
from gpmlip.noise import ForceNoise
from tests.gp_structures import batch_of, lj_clusters, lj_featurizer
from tests.structures import AR_EPSILON, AR_R_CUT, AR_SIGMA


def reference_energy(
    batch: Batch, pos: torch.Tensor, cell: torch.Tensor
) -> torch.Tensor:
    return lennard_jones(batch, pos, cell, AR_SIGMA, AR_EPSILON, AR_R_CUT)


def labelled_clusters(n: int, seed: int) -> Batch:
    atoms = lj_clusters(n, seed, n_atoms=3)
    fz = lj_featurizer()
    for structure in atoms:
        graph = batch_of([structure], AR_R_CUT)
        values = energy_and_derivatives(reference_energy, graph)
        structure.calc = SinglePointCalculator(
            structure,
            energy=values["energy"][0].item(),
            forces=values["forces"].numpy(),
        )
    return batch_of(atoms, fz.cutoff)


def fixed(value: float) -> Hyperparameter:
    return Hyperparameter(value, bounds=(value / 100, value * 100), fixed=True)


def model() -> GPModel:
    return GPModel(
        lj_featurizer(),
        AtomicUnits(),
        Scale(RBF(lengthscale=fixed(0.01)), scale=fixed(0.1)),
        ZeroMean(),
        Noise(PerStructure(fixed(1e-4)), force=ForceNoise(fixed(1e-4))),
    )


def finite_observations(
    energy: Callable[[torch.Tensor], torch.Tensor],
    positions: torch.Tensor,
    energy_rows: list[int],
    force_columns: list[int],
    step: float,
) -> torch.Tensor:
    rows = list(energy(positions)[energy_rows])
    for column in force_columns:
        delta = torch.zeros_like(positions)
        delta.view(-1)[column] = step
        negative = energy(positions - delta).sum(dim=0)
        positive = energy(positions + delta).sum(dim=0)
        rows.append((negative - positive) / (2 * step))
    return torch.stack(rows)


def mixed_labels() -> Batch:
    train = labelled_clusters(3, seed=3)
    train.has_energy[1] = False
    train.force_mask[:] = False
    train.force_mask[[4, 6]] = True
    return train


def finite_covariance(gp: GPModel, train: Batch, step: float) -> torch.Tensor:
    energies, forces = [0, 2], [12, 13, 14, 18, 19, 20]

    def energy_covariance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        u1 = gp.units(gp.featurizer, train, left, train.cell)
        u2 = gp.units(gp.featurizer, train, right, train.cell)
        weights = torch.nn.functional.one_hot(train.batch, num_classes=3).T
        weights = weights.to(left.dtype)
        kernel: torch.Tensor = gp.kernel(
            u1.features, u1.species, u2.features, u2.species
        )
        return weights @ kernel @ weights.T

    with torch.no_grad():
        return finite_observations(
            lambda left: (
                finite_observations(
                    lambda right: energy_covariance(left, right).T,
                    train.pos,
                    energies,
                    forces,
                    step,
                ).T
            ),
            train.pos,
            energies,
            forces,
            step,
        )


def test_mixed_labels_match_dense_covariance() -> None:
    train = mixed_labels()
    gp = model()
    observations = Observations.from_batch(train)
    expected_targets = torch.cat((train.energy[[0, 2]], train.forces[[4, 6]].flatten()))
    torch.testing.assert_close(observations.targets, expected_targets)
    numerical = finite_covariance(gp, train, 1e-5)
    analytical = observation_cross_covariance(gp, observations, observations).detach()
    torch.testing.assert_close(analytical[:2, :2], numerical[:2, :2])
    torch.testing.assert_close(
        analytical[:2, 2:], numerical[:2, 2:], rtol=2e-6, atol=1e-8
    )
    torch.testing.assert_close(
        analytical[2:, :2], numerical[2:, :2], rtol=2e-6, atol=1e-8
    )
    torch.testing.assert_close(
        analytical[2:, 2:], numerical[2:, 2:], rtol=2e-5, atol=1e-7
    )
    torch.testing.assert_close(analytical, analytical.T, rtol=0, atol=1e-12)
    assert torch.linalg.eigvalsh(analytical).min() >= -1e-12

    inference = ExactInference()
    inference.fit(gp, train, optimize=False)
    noisy = analytical + torch.eye(len(expected_targets), dtype=torch.float64) * 1e-8
    reference = torch.distributions.MultivariateNormal(
        torch.zeros_like(expected_targets), covariance_matrix=noisy
    )
    torch.testing.assert_close(
        inference.log_marginal_likelihood(gp, train),
        reference.log_prob(expected_targets),
    )


def test_forces_improve_held_out_lennard_jones_rmse() -> None:
    train = labelled_clusters(6, seed=8)
    test = labelled_clusters(5, seed=12)
    energy_only = train.clone()
    energy_only.force_mask.zero_()
    inference = ExactInference()
    energy_fit = inference.fit(model(), energy_only, optimize=False)
    joint_fit = inference.fit(model(), train, optimize=False)
    energy_only_error = energy_fit.predict(test)["forces"] - test.forces
    joint_error = joint_fit.predict(test)["forces"] - test.forces
    assert joint_error.square().mean().sqrt() < energy_only_error.square().mean().sqrt()

    prediction = joint_fit.predict(test, forces_covariance=True)
    assert torch.isfinite(prediction["forces_covariance"]).all()
    assert (prediction["forces_std"] > 0).all()

    positions = test.pos
    with torch.no_grad():
        numerical = finite_observations(
            lambda pos: joint_fit(test, pos, test.cell),
            positions,
            [],
            [0, 1, 2],
            1e-5,
        )
    torch.testing.assert_close(prediction["forces"][0], numerical, rtol=2e-6, atol=1e-8)


def test_force_only_default_noise_and_likelihood_gradient() -> None:
    train = labelled_clusters(2, seed=3)
    train.has_energy.zero_()
    train.force_mask[1::3] = False
    gp = model()
    gp.noise = Noise()
    lengthscale = Hyperparameter(0.01, bounds=(1e-4, 1.0))
    gp.kernel = Scale(RBF(lengthscale=lengthscale), scale=fixed(0.1))
    inference = ExactInference(OptimizationSettings(restarts=0, max_iter=3))
    inference.fit(gp, train, optimize=False)
    noise = gp.noise.force
    assert noise is not None
    torch.testing.assert_close(
        noise.sigma.value, 1e-2 * train.forces[train.force_mask].std(correction=0)
    )
    lml = inference.log_marginal_likelihood(gp, train)
    parameters = (noise.sigma.raw, lengthscale.raw)
    gradients = torch.autograd.grad(lml, parameters)
    for raw, gradient in zip(parameters, gradients, strict=True):
        with torch.no_grad():
            initial = raw.clone()
            step = 1e-4
            raw.copy_(initial + step)
            plus = inference.log_marginal_likelihood(gp, train)
            raw.copy_(initial - step)
            minus = inference.log_marginal_likelihood(gp, train)
            raw.copy_(initial)
        torch.testing.assert_close(
            gradient, (plus - minus) / (2 * step), atol=1e-6, rtol=1e-5
        )
    posterior = inference.fit(gp, train)
    assert posterior.report is not None
    start = posterior.report.starts[0]
    assert start.log_marginal_likelihood >= float(lml.detach())
    assert "noise.force.sigma" in start.final
    assert "noise.energy.sigma" not in start.final

    restored = model()
    restored.noise = Noise()
    restored.load_state_dict(gp.state_dict())
    torch.testing.assert_close(
        inference.log_marginal_likelihood(restored, train),
        inference.log_marginal_likelihood(gp, train),
    )
