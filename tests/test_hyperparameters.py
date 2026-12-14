"""Criteria 10 and 11: the hyperparameter transform and the auto rules."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from torch_geometric.data import Batch

from gpmlip import (
    RBF,
    AtomicUnits,
    CompositionMean,
    ExactInference,
    GlobalUnits,
    GPModel,
    Hyperparameter,
    Noise,
    PerAtom,
    PerStructure,
    Scale,
    SpeciesKernel,
    SpeciesUnits,
    ValleOganov,
    valle_oganov_blocks,
)
from gpmlip.units import Units
from tests.gp_structures import (
    CU,
    batch_of,
    composition_fit,
    compositions,
    cuau_cells,
    cuau_featurizer,
    labels,
    lj_clusters,
    lj_featurizer,
    n_atoms,
    reference_units,
    relative_error,
)

RTOL_ROUND_TRIP = 1e-12
RTOL_AUTO = 1e-10
LML_GRAD_STEP = 1e-4
LML_GRAD_RTOL = 1e-6
CARRY_MARGIN = 1e-3  # in log θ


# --- Criterion 10: the transform ----------------------------------------------


@pytest.mark.parametrize("bounds", [(0.01, 100.0), (1e-3, 10.0), (2.0, 3.0)])
def test_transform_stays_in_bounds_and_increases(bounds: tuple[float, float]) -> None:
    lo, hi = bounds
    u = torch.linspace(-50, 50, 10001, dtype=torch.float64)
    h = Hyperparameter(torch.full((len(u),), math.sqrt(lo * hi)), bounds=bounds)
    h.raw.data = u.clone()
    theta = h.value.detach()
    assert bool((theta >= lo).all()) and bool((theta <= hi).all())
    inner = u.abs() <= 30
    assert bool((theta[inner] > lo).all()) and bool((theta[inner] < hi).all())
    assert bool((theta[inner].diff() > 0).all())


def test_round_trip() -> None:
    lo, hi = 0.01, 100.0
    values = torch.tensor(
        [lo * (1 + 1e-6), 0.02, 0.5, 1.0, 7.0, 99.0, hi * (1 - 1e-6)],
        dtype=torch.float64,
    )
    h = Hyperparameter(torch.ones(len(values)), bounds=(lo, hi))
    h.set_value(values)
    assert relative_error(h.value.detach(), values) <= RTOL_ROUND_TRIP
    scalar = Hyperparameter(3.0, bounds=(lo, hi))
    assert abs(float(scalar.value) - 3.0) <= RTOL_ROUND_TRIP * 3.0


@pytest.mark.parametrize("value", [0.01, 100.0, 1e-3, 1e3])
def test_value_outside_open_interval_raises(value: float) -> None:
    with pytest.raises(ValueError):
        Hyperparameter(value, bounds=(0.01, 100.0))
    h = Hyperparameter(1.0, bounds=(0.01, 100.0))
    with pytest.raises(ValueError):
        h.set_value(value)


def test_carried_value_is_moved_inside_new_bounds() -> None:
    h = Hyperparameter()
    h.resolve(1.0, (0.1, 10.0))
    assert abs(float(h.value) - 1.0) <= RTOL_ROUND_TRIP
    h.resolve(5.0, (0.5, 2.0))  # the value carries over; the bounds follow
    assert abs(float(h.value) - 1.0) <= RTOL_ROUND_TRIP
    lo, hi = (float(b) for b in h.bounds)
    assert (lo, hi) == (0.5, 2.0)
    h.resolve(5.0, (2.0, 3.0))  # 1.0 is now below the lower bound
    assert abs(math.log(float(h.value)) - (math.log(2.0) + CARRY_MARGIN)) <= 1e-12


def test_fixed_hyperparameters_are_not_optimized() -> None:
    fz = lj_featurizer()
    train = batch_of(lj_clusters(20, seed=3), fz.cutoff)
    ell = Hyperparameter(12.0, bounds=(0.1, 1e3), fixed=True)
    kernel = Scale(RBF(lengthscale=ell))
    model = GPModel(fz, GlobalUnits(), kernel, noise=Noise(PerStructure()))
    assert bool(ell.fixed.all())
    ExactInference().fit(model, train)
    assert float(ell.value) == 12.0


def species_model(fz: ValleOganov) -> GPModel:
    kernel = SpeciesKernel(RBF(blocks=valle_oganov_blocks(fz)), fz.species)
    return GPModel(
        fz, SpeciesUnits(), kernel, CompositionMean(fz.species), Noise(PerAtom())
    )


def test_lml_gradient_at_auto_start() -> None:
    fz = cuau_featurizer()
    train = batch_of(cuau_cells(24, seed=5), fz.cutoff)
    model = species_model(fz)
    inference = ExactInference()
    inference.fit(model, train, optimize=False)
    hyperparameters = [h for _, h in model.hyperparameters()]
    raws = [h.raw for h in hyperparameters]
    lml = inference.log_marginal_likelihood(model, train)
    gradients = torch.autograd.grad(lml, raws)

    fd = []
    with torch.no_grad():
        for raw in raws:
            column = torch.zeros_like(raw)
            for k in range(raw.numel()):
                flat = raw.view(-1)
                original = float(flat[k])
                flat[k] = original + LML_GRAD_STEP
                plus = float(inference.log_marginal_likelihood(model, train))
                flat[k] = original - LML_GRAD_STEP
                minus = float(inference.log_marginal_likelihood(model, train))
                flat[k] = original
                column.view(-1)[k] = (plus - minus) / (2 * LML_GRAD_STEP)
            fd.append(column)
    auto = torch.cat([g.reshape(-1) for g in gradients])
    numeric = torch.cat([g.reshape(-1) for g in fd])
    assert len(auto) >= 8  # 5 block length scales, 2 species scales, noise
    assert float((auto - numeric).abs().max()) <= LML_GRAD_RTOL * float(
        auto.abs().max()
    )


# --- Criterion 11: auto values and bounds -----------------------------------


def median_distance(x: torch.Tensor) -> float:
    d = torch.pdist(x).numpy()
    return float(np.median(d[d > 0]))


def residuals(train: Batch, species: tuple[int, ...]) -> torch.Tensor:
    beta = composition_fit(train, species)
    return labels(train) - compositions(train, species) @ beta


def check_hyperparameter(
    h: Hyperparameter, value: torch.Tensor, lower: float, upper: float
) -> None:
    """θ = value; bounds = value · (lower, upper)."""
    got = h.value.detach()
    assert relative_error(got, value.expand_as(got)) <= RTOL_AUTO
    lo, hi = h.bounds
    assert relative_error(lo, (lower * value).expand_as(lo)) <= RTOL_AUTO
    assert relative_error(hi, (upper * value).expand_as(hi)) <= RTOL_AUTO


@pytest.mark.parametrize("kind", ["species", "atomic"])
def test_auto_rules(kind: str) -> None:
    fz = cuau_featurizer()
    train = batch_of(cuau_cells(12, seed=5), fz.cutoff)
    blocks = valle_oganov_blocks(fz)
    rbf = RBF(blocks=blocks)
    kernel = SpeciesKernel(rbf, fz.species)
    noise = PerAtom()
    units = SpeciesUnits() if kind == "species" else AtomicUnits()
    model = GPModel(fz, units, kernel, CompositionMean(fz.species), Noise(noise))
    ExactInference().fit(model, train, optimize=False)

    x, w, graph, _ = reference_units(kind, fz, train)
    x = x.detach()
    r = residuals(train, fz.species)
    n = int(train.cell.shape[0])
    sum_w2 = torch.zeros(n, dtype=torch.float64).index_add(0, graph, w**2)
    std = float(np.std(r.numpy()))

    ell = torch.tensor([median_distance(x[:, b]) for b in blocks], dtype=torch.float64)
    check_hyperparameter(rbf.lengthscale, ell, 1e-2, 1e2)
    a = torch.tensor(std / math.sqrt(float(sum_w2.mean())), dtype=torch.float64)
    check_hyperparameter(kernel.scale, a, 1e-2, 1e2)
    sigma = torch.tensor(
        1e-2 * std / math.sqrt(float(n_atoms(train).mean())), dtype=torch.float64
    )
    check_hyperparameter(noise.sigma, sigma, 1e-3, 1e2)


def test_auto_rules_global() -> None:
    fz = lj_featurizer()
    train = batch_of(lj_clusters(20, seed=3), fz.cutoff)
    kernel = Scale(RBF())
    noise = PerStructure()
    model = GPModel(fz, GlobalUnits(), kernel, noise=Noise(noise))
    ExactInference().fit(model, train, optimize=False)
    x = fz.global_features(train, train.pos, train.cell).detach()
    r = labels(train) - labels(train).mean()  # composition mean, one composition
    std = float(np.std(r.numpy()))
    rbf = kernel.base
    assert isinstance(rbf, RBF)
    check_hyperparameter(
        rbf.lengthscale,
        torch.tensor([median_distance(x)], dtype=torch.float64),
        1e-2,
        1e2,
    )
    check_hyperparameter(
        kernel.scale, torch.tensor(std, dtype=torch.float64), 1e-2, 1e2
    )
    check_hyperparameter(
        noise.sigma, torch.tensor(1e-2 * std, dtype=torch.float64), 1e-3, 1e2
    )


def test_block_without_distances_is_fixed_with_warning() -> None:
    fz = cuau_featurizer()
    cells = cuau_cells(12, seed=5)
    for atoms in cells:
        atoms.numbers[:] = CU
        atoms.calc = EMT()
        energy = float(atoms.get_potential_energy())
        atoms.calc = SinglePointCalculator(atoms, energy=energy)
    train = batch_of(cells, fz.cutoff)
    blocks = valle_oganov_blocks(fz)
    rbf = RBF(blocks=blocks)
    model = GPModel(
        fz,
        AtomicUnits(),
        SpeciesKernel(rbf, fz.species),
        CompositionMean(fz.species),
        Noise(PerAtom()),
    )
    with pytest.warns(UserWarning):
        ExactInference().fit(model, train, optimize=False)
    x = reference_units("atomic", fz, train)[0].detach()
    empty = [
        b
        for b, block in enumerate(blocks)
        if float(torch.pdist(x[:, block]).max()) == 0
    ]
    assert empty  # the gold blocks
    fixed = rbf.lengthscale.fixed
    for b in range(len(blocks)):
        assert bool(fixed[b]) == (b in empty)
        if b in empty:
            assert float(rbf.lengthscale.value[b]) == 1.0


@pytest.mark.parametrize("fixed", [False, True])
def test_constant_features_keep_explicit_lengthscale(fixed: bool) -> None:
    lengthscale = Hyperparameter(12.0, bounds=(2.0, 20.0), fixed=fixed)
    units = Units(
        torch.zeros(2, 1, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        torch.arange(2),
        torch.ones(2, dtype=torch.int64),
        2,
    )
    with pytest.warns(UserWarning, match="no non-zero distance"):
        RBF(lengthscale=lengthscale).resolve_auto(units, torch.zeros(2))
    assert float(lengthscale.value.detach()) == pytest.approx(12.0)
    assert tuple(float(bound) for bound in lengthscale.bounds) == (2.0, 20.0)
    assert bool(lengthscale.fixed)


def test_auto_bounds_follow_the_data() -> None:
    fz = cuau_featurizer()
    cells = cuau_cells(36, seed=5)
    small = batch_of(cells[:12], fz.cutoff)
    large = batch_of(cells, fz.cutoff)
    blocks = valle_oganov_blocks(fz)
    rbf = RBF(blocks=blocks)
    sigma = Hyperparameter("auto", bounds=(1e-4, 1.0))
    model = GPModel(
        fz,
        AtomicUnits(),
        SpeciesKernel(rbf, fz.species),
        CompositionMean(fz.species),
        Noise(PerAtom(sigma)),
    )
    inference = ExactInference()
    inference.fit(model, small, optimize=False)
    value_small = rbf.lengthscale.value.detach().clone()
    inference.fit(model, large, optimize=False)

    x_small = reference_units("atomic", fz, small)[0].detach()
    x_large = reference_units("atomic", fz, large)[0].detach()
    ell_small = torch.tensor(
        [median_distance(x_small[:, b]) for b in blocks], dtype=torch.float64
    )
    ell_large = torch.tensor(
        [median_distance(x_large[:, b]) for b in blocks], dtype=torch.float64
    )
    assert relative_error(ell_small, ell_large) > 1e-6  # the rule's result moves
    lo, hi = rbf.lengthscale.bounds
    assert relative_error(lo, ell_large / 100) <= RTOL_AUTO
    assert relative_error(hi, ell_large * 100) <= RTOL_AUTO
    # The value carries over from the first fit, inside the new bounds.
    log_margin = torch.minimum(
        (value_small / (ell_large / 100)).log(), ((ell_large * 100) / value_small).log()
    )
    assert float(log_margin.min()) >= CARRY_MARGIN
    assert relative_error(rbf.lengthscale.value.detach(), value_small) <= RTOL_AUTO
    # Explicit bounds never change.
    assert tuple(float(b) for b in sigma.bounds) == (1e-4, 1.0)
