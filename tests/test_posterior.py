"""Criteria 13, 14 and 17: immutability, invariance and batching, precision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest
import torch
from ase import Atoms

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
    valle_oganov_blocks,
)
from tests.gp_structures import (
    AGGREGATIONS,
    MAX_CONDITION,
    RTOL_DENSE,
    batch_of,
    condition_number,
    cuau_cells,
    cuau_featurizer,
    dense_training_covariance,
    lj_clusters,
    lj_featurizer,
    relative_error,
)
from tests.structures import rotation

RTOL_INVARIANCE = 1e-10


@dataclass(frozen=True)
class Fitted:
    kind: str
    fz: ValleOganov
    model: GPModel
    posterior: ExactPosterior
    train_atoms: list[Atoms]
    test_atoms: list[Atoms]


def kernel_for(kind: str, fz: ValleOganov) -> Kernel:
    if kind == "global":
        return Scale(RBF(blocks=valle_oganov_blocks(fz, global_=True)))
    return SpeciesKernel(RBF(blocks=valle_oganov_blocks(fz)), fz.species)


def model_for(kind: str, fz: ValleOganov) -> GPModel:
    return GPModel(
        fz,
        AGGREGATIONS[kind](),
        kernel_for(kind, fz),
        CompositionMean(fz.species),
        Noise(PerAtom()),
    )


@pytest.fixture(scope="module", params=list(AGGREGATIONS))
def fitted(request: pytest.FixtureRequest) -> Fitted:
    kind = request.param
    assert isinstance(kind, str)
    if kind == "global":
        fz = lj_featurizer()
        train_atoms = lj_clusters(20, seed=3)
        test_atoms = lj_clusters(3, seed=8)
    else:
        fz = cuau_featurizer()
        train_atoms = cuau_cells(24, seed=5)
        test_atoms = cuau_cells(3, seed=12, repeats=(1, 2))
    model = model_for(kind, fz)
    train = batch_of(train_atoms, fz.cutoff)
    posterior = ExactInference().fit(model, train, optimize=False)
    k = dense_training_covariance(model, kind, fz, train)
    assert condition_number(k) <= MAX_CONDITION
    return Fitted(kind, fz, model, posterior, train_atoms, test_atoms)


def predict_all(
    posterior: ExactPosterior, atoms: list[Atoms], cutoff: float
) -> dict[str, torch.Tensor]:
    batch = batch_of(atoms, cutoff)
    periodic = all(bool(a.pbc.all()) for a in atoms)
    return posterior.predict(
        batch, stress=periodic, energy_std_gradient=True, forces_covariance=True
    )


# --- Criterion 13 ---------------------------------------------------------------


def test_posterior_is_immutable() -> None:
    fz = cuau_featurizer()
    model = model_for("species", fz)
    train = batch_of(cuau_cells(24, seed=5), fz.cutoff)
    posterior = ExactInference().fit(model, train, optimize=False)
    test = batch_of(cuau_cells(3, seed=12), fz.cutoff)
    before = posterior.predict(test, energy_std_gradient=True)

    assert posterior.kernel is not model.kernel
    assert posterior.mean is not model.mean
    assert posterior.noise is not model.noise
    assert posterior.featurizer is not model.featurizer
    assert posterior.units is not model.units
    for module in (posterior.kernel, posterior.mean, posterior.noise):
        for parameter in module.parameters():
            assert not parameter.requires_grad

    with torch.no_grad():
        for _, h in model.hyperparameters():
            h.set_value(h.value * 1.5)
        mean = model.mean
        assert isinstance(mean, CompositionMean)
        mean.coefficients.mul_(2.0)
        fz.eta_atomic *= 2.0
    after = posterior.predict(test, energy_std_gradient=True)
    for key in before:
        assert torch.equal(before[key], after[key]), key


# --- Criterion 14 ---------------------------------------------------------------


def moved(
    atoms: Atoms, r: npt.NDArray[np.float64], t: npt.NDArray[np.float64]
) -> Atoms:
    out: Atoms = atoms.copy()
    out.positions = atoms.positions @ r.T + t
    out.cell = atoms.cell.array @ r.T
    return out


def test_invariance(fitted: Fitted) -> None:
    posterior, cutoff = fitted.posterior, fitted.fz.cutoff
    atoms = fitted.test_atoms[:1]
    reference = predict_all(posterior, atoms, cutoff)
    for seed in range(3):
        r = rotation(seed)
        t = np.random.default_rng(seed).normal(size=3)
        result = predict_all(posterior, [moved(a, r, t) for a in atoms], cutoff)
        rt = torch.as_tensor(r)
        expected = {
            "energy": reference["energy"],
            "energy_std": reference["energy_std"],
            "forces": reference["forces"] @ rt.T,
            "energy_std_gradient": reference["energy_std_gradient"] @ rt.T,
            "forces_covariance": rt @ reference["forces_covariance"] @ rt.T,
        }
        if "stress" in reference:
            expected["stress"] = rt @ reference["stress"] @ rt.T
        for key, value in expected.items():
            assert relative_error(result[key], value) <= RTOL_INVARIANCE, key
        eigenvalues = torch.linalg.eigvalsh(result["forces_covariance"])
        eigenvalues_ref = torch.linalg.eigvalsh(reference["forces_covariance"])
        assert relative_error(eigenvalues, eigenvalues_ref) <= RTOL_INVARIANCE


def test_batching(fitted: Fitted) -> None:
    posterior, cutoff = fitted.posterior, fitted.fz.cutoff
    together = predict_all(posterior, fitted.test_atoms, cutoff)
    alone = [predict_all(posterior, [a], cutoff) for a in fitted.test_atoms]
    for key in together:
        joined = torch.cat([part[key] for part in alone])
        assert relative_error(together[key], joined) <= RTOL_DENSE, key


def test_training_order_does_not_matter(fitted: Fitted) -> None:
    permutation = np.random.default_rng(0).permutation(len(fitted.train_atoms))
    shuffled = [fitted.train_atoms[k] for k in permutation]
    model = model_for(fitted.kind, fitted.fz)
    posterior = ExactInference().fit(
        model, batch_of(shuffled, fitted.fz.cutoff), optimize=False
    )
    cutoff = fitted.fz.cutoff
    before = predict_all(fitted.posterior, fitted.test_atoms, cutoff)
    after = predict_all(posterior, fitted.test_atoms, cutoff)
    for key in before:
        assert relative_error(after[key], before[key]) <= RTOL_DENSE, key


# --- Criterion 17 ---------------------------------------------------------------


def test_float64(fitted: Fitted) -> None:
    fz, model, posterior = fitted.fz, fitted.model, fitted.posterior
    batch = batch_of(fitted.test_atoms, fz.cutoff)
    units = model.units(fz, batch, batch.pos, batch.cell)
    tensors = {
        "units.features": units.features,
        "units.weight": units.weight,
        "kernel": posterior.kernel(
            units.features, units.species, units.features, units.species
        ),
        "support.features": posterior.support.features,
        "support.weight": posterior.support.weight,
        "coefficients": posterior.coefficients,
    }
    for module_name, module in (
        ("kernel", posterior.kernel),
        ("mean", posterior.mean),
        ("noise", posterior.noise),
    ):
        for name, tensor in [*module.named_parameters(), *module.named_buffers()]:
            if tensor.is_floating_point():
                tensors[f"{module_name}.{name}"] = tensor
    for key, value in predict_all(posterior, fitted.test_atoms, fz.cutoff).items():
        tensors[f"predict.{key}"] = value
    tensors["energy_covariance"] = posterior.energy_covariance(batch)
    tensors["noise_variance"] = posterior.noise_variance(batch)
    for name, tensor in tensors.items():
        assert tensor.dtype == torch.float64, name
    assert units.graph.dtype == torch.int64
    assert units.species.dtype == torch.int64
