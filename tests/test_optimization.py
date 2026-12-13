"""Criterion 12: optimization of the hyperparameters."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch_geometric.data import Batch

from gpmlip import (
    RBF,
    ExactInference,
    GlobalUnits,
    GPModel,
    Hyperparameter,
    Kernel,
    Noise,
    OptimizationSettings,
    PerStructure,
    Scale,
)
from tests.gp_structures import batch_of, lj_clusters, lj_featurizer


@pytest.fixture(scope="module")
def train() -> Batch:
    return batch_of(lj_clusters(20, seed=3), lj_featurizer().cutoff)


def lj_model(kernel: Kernel | None = None) -> GPModel:
    kernel = Scale(RBF()) if kernel is None else kernel
    return GPModel(lj_featurizer(), GlobalUnits(), kernel, noise=Noise(PerStructure()))


def values(model: GPModel) -> dict[str, torch.Tensor]:
    return {name: h.value.detach().clone() for name, h in model.hyperparameters()}


def test_optimization(train: Batch) -> None:
    model = lj_model()
    settings = OptimizationSettings(restarts=3, seed=7)
    inference = ExactInference(settings)
    inference.fit(model, train, optimize=False)
    initial = float(inference.log_marginal_likelihood(model, train))
    twin = copy.deepcopy(model)

    posterior = inference.fit(model, train)
    final = float(inference.log_marginal_likelihood(model, train))
    assert final >= initial

    report = posterior.report
    assert report is not None
    assert len(report.starts) == 1 + settings.restarts
    lmls = [s.log_marginal_likelihood for s in report.starts]
    assert report.best == max(range(len(lmls)), key=lmls.__getitem__)
    best = report.starts[report.best]
    assert best.reason != "failed"
    assert abs(best.log_marginal_likelihood - final) <= 1e-10 * abs(final)
    current = values(model)
    assert current.keys() == best.final.keys()
    for name, value in current.items():
        assert torch.equal(value, best.final[name].to(value.dtype)), name

    # Restart draws lie within the bounds.
    bounds = {name: h.bounds for name, h in model.hyperparameters()}
    for start in report.starts[1:]:
        for name, value in start.initial.items():
            lo, hi = bounds[name]
            assert bool((value >= lo).all()) and bool((value <= hi).all()), name

    # Same seed, same result.
    ExactInference(settings).fit(twin, train)
    for name, value in values(twin).items():
        assert torch.equal(value, current[name]), name


def test_bound_hit_is_reported(train: Batch) -> None:
    # The optimal length scale of these residuals is about 40; cap it at 10.
    ell = Hyperparameter(5.0, bounds=(1.0, 10.0))
    model = lj_model(Scale(RBF(lengthscale=ell)))
    names = [name for name, h in model.hyperparameters() if h is ell]
    assert len(names) == 1
    posterior = ExactInference(OptimizationSettings(restarts=0)).fit(model, train)
    assert posterior.report is not None
    best = posterior.report.starts[posterior.report.best]
    assert names[0] in best.bound_hits
    assert math.log(10.0 / float(ell.value)) <= 1e-3


class Fragile(Kernel):
    """1 while t < threshold, −1 beyond: K indefinite, Cholesky fails."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold
        self.t = Hyperparameter(0.5, bounds=(1e-2, 1e2))

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        sign = 1.0 if float(self.t.value) < self.threshold else -1.0
        ones = torch.ones(x1.shape[0], x2.shape[0], dtype=x1.dtype)
        return sign * ones * self.t.value**0


def test_failed_start_is_reported_and_not_kept(train: Batch) -> None:
    fragile = Fragile(threshold=1.0)  # about half the restart draws fail
    model = lj_model(Scale(RBF()) * fragile)
    posterior = ExactInference(OptimizationSettings(restarts=8)).fit(model, train)
    report = posterior.report
    assert report is not None
    name = next(n for n, h in model.hyperparameters() if h is fragile.t)
    failing = [float(s.initial[name]) >= 1.0 for s in report.starts]
    assert any(failing) and not all(failing)
    for start, fails in zip(report.starts, failing, strict=True):
        assert (start.reason == "failed") == fails
        if fails:
            assert start.log_marginal_likelihood == -math.inf
    assert report.starts[report.best].reason != "failed"
    assert float(fragile.t.value) < 1.0
    current = values(model)
    for key, value in report.starts[report.best].final.items():
        assert torch.equal(current[key], value.to(current[key].dtype)), key


def test_every_start_failing_raises(train: Batch) -> None:
    # The threshold is t's lower bound: every value t can take fails.
    model = lj_model(Scale(RBF()) * Fragile(threshold=1e-2))
    with pytest.raises(RuntimeError):
        ExactInference(OptimizationSettings(restarts=2)).fit(model, train)
