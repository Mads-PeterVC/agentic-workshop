"""Criteria 3, 5 and 6: dense references, aggregations agree, mean interface."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import MultivariateNormal
from torch_geometric.data import Batch

from gpmlip import (
    RBF,
    AtomicUnits,
    CompositionMean,
    ExactInference,
    GlobalUnits,
    GPModel,
    Hyperparameter,
    Kernel,
    Mean,
    Noise,
    OptimizationSettings,
    PerAtom,
    PerAtomSquared,
    PerStructure,
    Scale,
    SpeciesKernel,
    SpeciesUnits,
    ValleOganov,
    ZeroMean,
    valle_oganov_blocks,
)
from gpmlip.model import prior_cross_covariance
from gpmlip.noise import EnergyNoise
from tests.gp_structures import (
    AGGREGATIONS,
    MAX_CONDITION,
    RTOL_DENSE,
    batch_of,
    composition_fit,
    compositions,
    condition_number,
    cuau_cells,
    cuau_featurizer,
    dense_training_covariance,
    labels,
    lj_clusters,
    lj_featurizer,
    n_atoms,
    prior_covariance,
    reference_units,
    relative_error,
    sorted_units,
    unlabelled,
)

NOISES: dict[str, type[EnergyNoise]] = {
    "per_atom": PerAtom,
    "per_structure": PerStructure,
    "per_atom_squared": PerAtomSquared,
}


def data(kind: str) -> tuple[ValleOganov, Batch, Batch]:
    if kind == "global":
        fz = lj_featurizer()
        return (
            fz,
            batch_of(lj_clusters(20, seed=3), fz.cutoff),
            batch_of(lj_clusters(5, seed=4), fz.cutoff),
        )
    fz = cuau_featurizer()
    return (
        fz,
        batch_of(cuau_cells(24, seed=5), fz.cutoff),
        batch_of(cuau_cells(6, seed=6), fz.cutoff),
    )


def default_kernel(kind: str, fz: ValleOganov) -> Kernel:
    if kind == "global":
        return Scale(RBF(blocks=valle_oganov_blocks(fz, global_=True)))
    return SpeciesKernel(RBF(blocks=valle_oganov_blocks(fz)), fz.species)


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("kind", AGGREGATIONS)
def test_dense_reference(kind: str, noise: str) -> None:
    fz, train, test = data(kind)
    model = GPModel(
        fz,
        AGGREGATIONS[kind](),
        default_kernel(kind, fz),
        CompositionMean(fz.species),
        Noise(NOISES[noise]()),
    )
    inference = ExactInference()
    posterior = inference.fit(model, train, optimize=False)

    # Units against the theory post's table.
    units = model.units(fz, train, train.pos, train.cell)
    assert units.n_graphs == int(train.cell.shape[0])
    got = sorted_units(units.features, units.weight, units.graph, units.species)
    want = sorted_units(*reference_units(kind, fz, train))
    for a, b in zip(got, want, strict=True):
        assert a.shape == b.shape
        assert torch.allclose(a.to(b.dtype), b, rtol=RTOL_DENSE, atol=0.0)

    # Marginal likelihood against a dense multivariate normal.
    k = dense_training_covariance(model, kind, fz, train)
    assert condition_number(k) <= MAX_CONDITION
    beta = composition_fit(train, fz.species)
    m = compositions(train, fz.species) @ beta
    y = labels(train)
    lml_ref = float(MultivariateNormal(m, covariance_matrix=k).log_prob(y))
    lml = float(inference.log_marginal_likelihood(model, train))
    assert abs(lml - lml_ref) <= RTOL_DENSE * abs(lml_ref)

    # Posterior mean and covariance against dense solves.
    n, n_test = int(train.cell.shape[0]), int(test.cell.shape[0])
    with torch.no_grad():
        u_train = reference_units(kind, fz, train)
        u_test = reference_units(kind, fz, test)
        k_star = prior_covariance(model.kernel, u_test, n_test, u_train, n)
        k_test = prior_covariance(model.kernel, u_test, n_test, u_test, n_test)
    m_test = compositions(test, fz.species) @ beta
    mean_ref = m_test + k_star @ torch.linalg.solve(k, y - m)
    cov_ref = k_test - k_star @ torch.linalg.solve(k, k_star.T)
    mean = posterior(test, test.pos, test.cell).detach()
    assert relative_error(mean, mean_ref) <= RTOL_DENSE
    cov = posterior.energy_covariance(test).detach()
    assert relative_error(cov, cov_ref) <= RTOL_DENSE
    variance = posterior.energy_cross_covariance(
        test, test.pos, test.cell, test.pos, test.cell, diagonal=True
    ).detach()
    assert relative_error(variance, cov_ref.diagonal()) <= RTOL_DENSE

    # The noise variance of each structure.
    sigma = float(model.noise.energy.sigma.value)
    nu = {"per_atom": n_atoms(test), "per_structure": torch.ones(n_test)}
    nu["per_atom_squared"] = n_atoms(test) ** 2
    expected = sigma**2 * nu[noise].to(torch.float64)
    assert relative_error(posterior.noise_variance(test), expected) <= RTOL_DENSE


def test_test_data_have_several_sizes() -> None:
    _, train, test = data("atomic")
    assert len(set(n_atoms(train).tolist())) == 3
    assert len(set(n_atoms(test).tolist())) >= 2


class SpeciesLinear(Kernel):
    """δ(z, z′) x·x′, defined here through the Kernel interface."""

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        return (z1[:, None] == z2[None, :]).to(x1.dtype) * (x1 @ x2.T)


def test_species_and_atomic_units_agree() -> None:
    fz, train, test = data("atomic")
    n = int(train.cell.shape[0])
    with torch.no_grad():
        u = reference_units("atomic", fz, train)
        trace = float(prior_covariance(SpeciesLinear(), u, n, u, n).trace())
    # Noise small enough to matter, large enough for κ(K) ≤ 1e6.
    sigma = (trace / (1e5 * float(n_atoms(train).min()))) ** 0.5

    def model(units: SpeciesUnits | AtomicUnits) -> GPModel:
        noise = Noise(PerAtom(Hyperparameter(sigma, bounds=(sigma / 10, sigma * 10))))
        return GPModel(fz, units, SpeciesLinear(), CompositionMean(fz.species), noise)

    species, atomic = model(SpeciesUnits()), model(AtomicUnits())
    inference = ExactInference()
    post_s = inference.fit(species, train, optimize=False)
    post_a = inference.fit(atomic, train, optimize=False)
    assert (
        condition_number(dense_training_covariance(atomic, "atomic", fz, train))
        <= MAX_CONDITION
    )

    prior_s = species.energy_cross_covariance(
        test, test.pos, test.cell, test.pos, test.cell
    ).detach()
    prior_a = atomic.energy_cross_covariance(
        test, test.pos, test.cell, test.pos, test.cell
    ).detach()
    assert relative_error(prior_s, prior_a) <= RTOL_DENSE

    lml_s = float(inference.log_marginal_likelihood(species, train))
    lml_a = float(inference.log_marginal_likelihood(atomic, train))
    assert abs(lml_s - lml_a) <= RTOL_DENSE * abs(lml_a)

    pred_s = post_s.predict(test, energy_std_gradient=True)
    pred_a = post_a.predict(test, energy_std_gradient=True)
    assert pred_s.keys() == pred_a.keys()
    for key in pred_a:
        assert relative_error(pred_s[key], pred_a[key]) <= RTOL_DENSE, key


class ConstantPrior(Mean):
    """Zero mean with a constant prior N(0, b²): basis 1, covariance b²."""

    def __init__(self, b: float) -> None:
        super().__init__()
        self.b = b

    def forward(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        return torch.zeros(int(cell.shape[0]), dtype=pos.dtype)

    def basis(self, batch: Batch) -> torch.Tensor:
        return torch.ones(int(batch.cell.shape[0]), 1, dtype=torch.float64)

    def basis_covariance(self) -> torch.Tensor:
        return torch.full((1, 1), self.b**2, dtype=torch.float64)


class Constant(Kernel):
    """k = b², defined here through the Kernel interface."""

    def __init__(self, b: float) -> None:
        super().__init__()
        self.b = b

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        return torch.full((x1.shape[0], x2.shape[0]), self.b**2, dtype=x1.dtype)


def fixed_rbf(fz: ValleOganov) -> Scale:
    ell = Hyperparameter(12.0, bounds=(0.1, 1e3))
    scale = Hyperparameter(0.01, bounds=(1e-4, 1.0))
    return Scale(RBF(lengthscale=ell), scale=scale)


def test_prior_cross_covariance_between_independent_batches() -> None:
    fz, train, test = data("global")
    mean = ConstantPrior(0.1)
    kernel = fixed_rbf(fz)
    units = GlobalUnits()
    left = units(fz, train, train.pos, train.cell)
    right = units(fz, test, test.pos, test.cell)
    expected = (
        prior_covariance(
            kernel,
            reference_units("global", fz, train),
            left.n_graphs,
            reference_units("global", fz, test),
            right.n_graphs,
        )
        + 0.1**2
    )
    cross = prior_cross_covariance(kernel, mean, left, right, train, test)
    reverse = prior_cross_covariance(kernel, mean, right, left, test, train)
    torch.testing.assert_close(cross, expected, rtol=RTOL_DENSE, atol=0)
    torch.testing.assert_close(reverse, expected.T, rtol=RTOL_DENSE, atol=0)


def test_mean_with_covariance_equals_constant_kernel() -> None:
    fz, train, test = data("global")
    b = 0.1  # eV, about the mean Lennard-Jones energy of the clusters

    def noise() -> Noise:
        return Noise(PerStructure(Hyperparameter(1e-3, bounds=(1e-5, 1.0))))

    with_mean = GPModel(fz, GlobalUnits(), fixed_rbf(fz), ConstantPrior(b), noise())
    with_kernel = GPModel(
        fz, GlobalUnits(), fixed_rbf(fz) + Constant(b), ZeroMean(), noise()
    )
    inference = ExactInference()
    post_m = inference.fit(with_mean, train, optimize=False)
    post_k = inference.fit(with_kernel, train, optimize=False)
    k = dense_training_covariance(with_mean, "global", fz, train)
    assert condition_number(k) <= MAX_CONDITION

    lml_m = float(inference.log_marginal_likelihood(with_mean, train))
    lml_k = float(inference.log_marginal_likelihood(with_kernel, train))
    assert abs(lml_m - lml_k) <= RTOL_DENSE * abs(lml_k)
    lml_ref = float(
        MultivariateNormal(torch.zeros(len(k)), covariance_matrix=k).log_prob(
            labels(train)
        )
    )
    assert abs(lml_m - lml_ref) <= RTOL_DENSE * abs(lml_ref)

    pred_m = post_m.predict(test, energy_std_gradient=True)
    pred_k = post_k.predict(test, energy_std_gradient=True)
    for key in pred_k:
        assert relative_error(pred_m[key], pred_k[key]) <= RTOL_DENSE, key
    cov_m = post_m.energy_covariance(test).detach()
    cov_k = post_k.energy_covariance(test).detach()
    assert relative_error(cov_m, cov_k) <= RTOL_DENSE


class Offset(Mean):
    """m_s = −c, with c > 0 a hyperparameter."""

    def __init__(self) -> None:
        super().__init__()
        self.c = Hyperparameter(0.01, bounds=(1e-4, 10.0))

    def forward(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        return -self.c.value * torch.ones(int(cell.shape[0]), dtype=pos.dtype)


def test_mean_hyperparameter_is_optimized() -> None:
    fz, train, _ = data("global")
    mean = Offset()
    model = GPModel(fz, GlobalUnits(), Scale(RBF()), mean, Noise(PerStructure()))
    names = {name for name, h in model.hyperparameters() if h is mean.c}
    assert len(names) == 1
    name = names.pop()
    posterior = ExactInference(OptimizationSettings(restarts=0)).fit(model, train)
    assert posterior.report is not None
    best = posterior.report.starts[posterior.report.best]
    assert name in best.initial and name in best.final
    assert abs(float(mean.c.value) - 0.01) > 1e-4  # moved from its start
    assert torch.allclose(best.final[name], mean.c.value.detach())


def test_composition_mean_ignores_unlabelled() -> None:
    fz = cuau_featurizer()
    cells = cuau_cells(24, seed=5)
    extra = [unlabelled(a) for a in cuau_cells(6, seed=7)]
    mixed = batch_of(cells[:12] + extra[:3] + cells[12:] + extra[3:], fz.cutoff)
    clean = batch_of(cells, fz.cutoff)
    test = batch_of(cuau_cells(6, seed=6), fz.cutoff)
    assert int(torch.as_tensor(mixed.has_energy).sum()) == len(cells)

    def fit(train: Batch) -> tuple[GPModel, dict[str, torch.Tensor]]:
        model = GPModel(
            fz,
            AtomicUnits(),
            default_kernel("atomic", fz),
            CompositionMean(fz.species),
            Noise(PerAtom()),
        )
        posterior = ExactInference().fit(model, train, optimize=False)
        return model, posterior.predict(test)

    model_mixed, pred_mixed = fit(mixed)
    _, pred_clean = fit(clean)
    mean = model_mixed.mean
    assert isinstance(mean, CompositionMean)
    beta = composition_fit(mixed, fz.species)
    assert relative_error(mean.coefficients, beta) <= RTOL_DENSE
    assert relative_error(beta, composition_fit(clean, fz.species)) <= RTOL_DENSE
    for key in pred_clean:
        assert relative_error(pred_mixed[key], pred_clean[key]) <= RTOL_DENSE, key


def test_composition_mean_at_fixed_composition_is_the_mean_energy() -> None:
    fz, train, test = data("global")
    model = GPModel(fz, GlobalUnits(), Scale(RBF()), CompositionMean(fz.species))
    ExactInference().fit(model, train, optimize=False)
    m = model.mean(test, test.pos, test.cell).detach()
    expected = labels(train).mean()
    assert relative_error(m, expected.expand_as(m)) <= RTOL_DENSE
