"""Criteria 7, 8 and 9: forces, stress, the energy std gradient and the force
covariance against central finite differences.

Every test structure keeps every pair at least 1e-3 Å from r_a (features use
n_σ = 8, so r_a is the only non-smooth point), and lies away from the training
data: σ_E at least 0.1 times the prior standard deviation of its energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from ase import Atoms
from torch_geometric.data import Batch

from gpmlip import (
    RBF,
    CompositionMean,
    ExactInference,
    ExactPosterior,
    GPModel,
    Kernel,
    Noise,
    PerAtom,
    Scale,
    SpeciesKernel,
    ValleOganov,
    ZeroMean,
    valle_oganov_blocks,
)
from gpmlip.derivatives import energy_and_derivatives
from gpmlip.uncertainty import energy_std_gradient, forces_covariance
from tests.gp_structures import (
    AGGREGATIONS,
    AWAY,
    FD_ATOL,
    FD_RTOL,
    FD_STEP,
    FORCE_COV_RTOL,
    FORCE_COV_STEP,
    MAX_CONDITION,
    R_A_MARGIN,
    angular_margin,
    ar_crystals,
    batch_of,
    condition_number,
    copies,
    cuau_cells,
    cuau_featurizer,
    dense_training_covariance,
    displaced,
    first_with_margin,
    lj_clusters,
    lj_featurizer,
    rattled,
    strained,
)


@dataclass(frozen=True)
class Case:
    model: GPModel
    posterior: ExactPosterior
    test: Batch
    periodic: bool


def test_constant_energy_and_covariance_have_zero_derivatives() -> None:
    fz = lj_featurizer()
    batch = batch_of(ar_crystals(2, seed=3), fz.cutoff)

    def constant_covariance(
        batch: Batch,
        pos1: torch.Tensor,
        cell1: torch.Tensor,
        pos2: torch.Tensor,
        cell2: torch.Tensor,
        diagonal: bool = False,
    ) -> torch.Tensor:
        return torch.ones_like(batch.energy)

    result = energy_and_derivatives(ZeroMean(), batch, stress=True)
    torch.testing.assert_close(result["forces"], torch.zeros_like(batch.pos))
    torch.testing.assert_close(result["stress"], torch.zeros_like(batch.cell))
    torch.testing.assert_close(
        energy_std_gradient(constant_covariance, batch), torch.zeros_like(batch.pos)
    )
    covariance = forces_covariance(constant_covariance, batch)
    torch.testing.assert_close(covariance, batch.pos.new_zeros(len(batch.pos), 3, 3))


def test_prediction_under_no_grad() -> None:
    case = build("global_periodic")
    expected = case.posterior.predict(
        case.test, stress=True, energy_std_gradient=True, forces_covariance=True
    )
    with torch.no_grad():
        actual = case.posterior.predict(
            case.test, stress=True, energy_std_gradient=True, forces_covariance=True
        )
    torch.testing.assert_close(actual, expected)


def kernel_for(kind: str, fz: ValleOganov) -> Kernel:
    if kind == "global":
        return Scale(RBF(blocks=valle_oganov_blocks(fz, global_=True)))
    return SpeciesKernel(RBF(blocks=valle_oganov_blocks(fz)), fz.species)


def build(name: str) -> Case:
    kind = "global" if name.startswith("global") else name
    test_atoms: Atoms
    if name == "global":
        fz = lj_featurizer()
        train_atoms = lj_clusters(20, seed=3)
        # A rattled training cluster: away from the data, yet correlated with it.
        test_atoms = first_with_margin([rattled(a, 0.3, 1) for a in train_atoms[:5]])
    elif name == "global_periodic":
        fz = lj_featurizer()
        train_atoms = ar_crystals(20, seed=9)
        test_atoms = first_with_margin(ar_crystals(20, seed=10, rattle=0.3))
    else:
        fz = cuau_featurizer()
        train_atoms = cuau_cells(24, seed=5)
        candidates = cuau_cells(20, seed=12, repeats=(1,), rattle=0.2)
        test_atoms = first_with_margin(
            [a for a in candidates if len(set(a.numbers.tolist())) == 2]
        )
    assert angular_margin(test_atoms) >= R_A_MARGIN
    train = batch_of(train_atoms, fz.cutoff)
    model = GPModel(
        fz,
        AGGREGATIONS[kind](),
        kernel_for(kind, fz),
        CompositionMean(fz.species),
        Noise(PerAtom()),
    )
    posterior = ExactInference().fit(model, train, optimize=False)
    assert (
        condition_number(dense_training_covariance(model, kind, fz, train))
        <= MAX_CONDITION
    )
    test = batch_of([test_atoms], fz.cutoff)

    # Away from the training data.
    prior = model.energy_cross_covariance(
        test, test.pos, test.cell, test.pos, test.cell, diagonal=True
    ).detach()
    std = posterior.predict(test, forces=False)["energy_std"]
    assert float(std[0]) >= AWAY * float(prior[0].sqrt())
    return Case(model, posterior, test, bool(test_atoms.pbc.all()))


CASES = ["global", "global_periodic", "species", "atomic"]


@pytest.fixture(scope="module", params=CASES)
def case(request: pytest.FixtureRequest) -> Case:
    name = request.param
    assert isinstance(name, str)
    return build(name)


def fd_tolerance(values: torch.Tensor) -> float:
    return FD_RTOL * float(values.abs().max()) + FD_ATOL


def test_forces_and_stress(case: Case) -> None:
    test, posterior = case.test, case.posterior
    pos, cell = test.pos.detach(), test.cell.detach()
    result = posterior.predict(test, stress=case.periodic)
    forces = result["forces"]
    assert forces.shape == pos.shape

    n = pos.shape[0]
    positions = [
        displaced(pos, i, c, sign * FD_STEP)
        for i in range(n)
        for c in range(3)
        for sign in (1.0, -1.0)
    ]
    shifted = copies(test, positions)
    energies = posterior(shifted, shifted.pos, shifted.cell).detach()
    fd = -(energies[0::2] - energies[1::2]).reshape(n, 3) / (2 * FD_STEP)
    assert float((forces - fd).abs().max()) <= fd_tolerance(forces)

    if not case.periodic:
        return
    stress = result["stress"][0]
    volume = float(torch.linalg.det(cell[0]).abs())
    positions, cells = [], []
    for a in range(3):
        for b in range(3):
            for sign in (1.0, -1.0):
                strain = torch.zeros(3, 3, dtype=torch.float64)
                strain[a, b] = sign * FD_STEP
                p, c = strained(pos, cell[0], strain)
                positions.append(p)
                cells.append(c)
    shifted = copies(test, positions, cells)
    energies = posterior(shifted, shifted.pos, shifted.cell).detach()
    fd = (energies[0::2] - energies[1::2]).reshape(3, 3) / (2 * FD_STEP) / volume
    assert float((stress - fd).abs().max()) <= fd_tolerance(stress)


def test_energy_std_gradient(case: Case) -> None:
    test, posterior = case.test, case.posterior
    pos = test.pos.detach()
    gradient = posterior.predict(test, forces=False, energy_std_gradient=True)[
        "energy_std_gradient"
    ]
    assert gradient.shape == pos.shape
    n = pos.shape[0]
    positions = [
        displaced(pos, i, c, sign * FD_STEP)
        for i in range(n)
        for c in range(3)
        for sign in (1.0, -1.0)
    ]
    shifted = copies(test, positions)
    std = posterior.predict(shifted, forces=False)["energy_std"]
    fd = (std[0::2] - std[1::2]).reshape(n, 3) / (2 * FD_STEP)
    assert float((gradient - fd).abs().max()) <= fd_tolerance(gradient)


def second_difference(case: Case, prior: bool) -> torch.Tensor:
    """[κ++ − κ+− − κ−+ + κ−−] / 4h² for every (atom, c, d), (n, 3, 3)."""
    test = case.test
    pos = test.pos.detach()
    h = FORCE_COV_STEP
    n = pos.shape[0]
    first, second, signs = [], [], []
    for i in range(n):
        for c in range(3):
            for d in range(3):
                for s1 in (1.0, -1.0):
                    for s2 in (1.0, -1.0):
                        first.append(displaced(pos, i, c, s1 * h))
                        second.append(displaced(pos, i, d, s2 * h))
                        signs.append(s1 * s2)
    batch = copies(test, first)
    pos2 = torch.cat(second)
    covariance = case.model if prior else case.posterior
    kappa = covariance.energy_cross_covariance(
        batch, batch.pos, batch.cell, pos2, batch.cell, diagonal=True
    ).detach()
    weighted = kappa * torch.tensor(signs, dtype=torch.float64)
    return weighted.reshape(n, 3, 3, 4).sum(-1) / (4 * h**2)


def test_forces_covariance(case: Case) -> None:
    test, posterior = case.test, case.posterior
    n = test.pos.shape[0]
    default = posterior.predict(test)
    assert set(default) == {"energy", "forces", "energy_std"}
    result = posterior.predict(test, forces_covariance=True)
    assert set(result) == {
        "energy",
        "forces",
        "energy_std",
        "forces_covariance",
        "forces_std",
    }
    covariance = result["forces_covariance"]
    assert covariance.shape == (n, 3, 3)
    assert result["forces_std"].shape == (n, 3)

    fd = second_difference(case, prior=False)
    prior = second_difference(case, prior=True)
    prior_variance = float(prior.diagonal(dim1=1, dim2=2).max())
    assert prior_variance > 0
    error = float((covariance - fd).abs().max())
    assert error <= FORCE_COV_RTOL * prior_variance

    variances = covariance.diagonal(dim1=1, dim2=2)
    assert float(variances.min()) >= -1e-10 * prior_variance
    expected_std = variances.clamp_min(0).sqrt()
    assert torch.allclose(result["forces_std"], expected_std, rtol=1e-12, atol=0)
    # The posterior, not only the prior, is exercised.
    reduction = prior.diagonal(dim1=1, dim2=2) - variances
    assert float(reduction.max()) >= 0.1 * prior_variance
