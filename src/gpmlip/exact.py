"""Exact inference: marginal likelihood, optimization and the exact posterior.

See docs/theory/02_exact_gp_energies.qmd, sections "ExactInference",
"ExactPosterior" and "Optimization".
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch_geometric.data import Batch

from gpmlip import uncertainty
from gpmlip.derivatives import energy_and_derivatives
from gpmlip.featurizers import Featurizer, GlobalFeaturizer
from gpmlip.graph import atom_graph
from gpmlip.hyperparameters import Hyperparameter
from gpmlip.kernels import Kernel
from gpmlip.means import Mean
from gpmlip.model import (
    GPModel,
    mean_covariance,
    prior_cross_covariance,
    segment_rows,
)
from gpmlip.noise import Noise
from gpmlip.units import Aggregation, GlobalUnits, Units

StopReason = Literal["converged", "max_iter", "failed"]

BOUND_HIT = 1e-3  # in log θ: a hyperparameter this close to a bound hit it
VOLUME_RTOL = 1e-10  # non-periodic cell volumes compared for global units
LOG_2PI = math.log(2 * math.pi)


class CholeskyError(RuntimeError):
    """The training covariance is not numerically positive definite."""


@dataclass(frozen=True)
class OptimizationSettings:
    restarts: int = 4
    max_iter: int = 500
    tolerance_grad: float = 1e-7
    tolerance_change: float = 1e-9
    seed: int = 0


@dataclass(frozen=True)
class StartReport:
    """One start of the optimizer. Values are keyed by the names of
    `GPModel.hyperparameters()`. A failed start has log marginal likelihood
    -inf."""

    initial: dict[str, torch.Tensor]
    final: dict[str, torch.Tensor]
    log_marginal_likelihood: float
    iterations: int
    reason: StopReason
    bound_hits: tuple[str, ...]


@dataclass(frozen=True)
class OptimizationReport:
    starts: tuple[StartReport, ...]
    best: int  # index of the start whose hyperparameters were kept


# --- Training data ------------------------------------------------------------


def _n_atoms(batch: Batch) -> torch.Tensor:
    n_graphs = int(batch.cell.shape[0])
    return torch.bincount(atom_graph(batch), minlength=n_graphs).to(torch.float64)


def _periodic(batch: Batch) -> torch.Tensor:
    return torch.as_tensor(batch.pbc, dtype=torch.bool).reshape(-1, 3).all(dim=1)


def _volumes(batch: Batch) -> torch.Tensor:
    volume: torch.Tensor = torch.linalg.det(batch.cell.detach()).abs()
    return volume


def _fixed_size(featurizer: Featurizer, units: Aggregation) -> bool:
    return (
        isinstance(units, GlobalUnits)
        and isinstance(featurizer, GlobalFeaturizer)
        and featurizer.global_fixed_size
    )


@dataclass(frozen=True)
class GlobalDomain:
    """The structures global features are comparable with: one atom count
    and, if the training data had non-periodic structures, one volume."""

    n_atoms: int
    volume: float | None

    @staticmethod
    def of(batch: Batch) -> GlobalDomain:
        counts = _n_atoms(batch)
        if not bool((counts == counts[0]).all()):
            raise ValueError(
                "global units of this featurizer need one number of atoms; the "
                f"training structures have {sorted(set(counts.int().tolist()))}"
            )
        volumes = _volumes(batch)[~_periodic(batch)]
        volume = None
        if len(volumes):
            volume = float(volumes[0])
            if bool(((volumes - volume).abs() > VOLUME_RTOL * volume).any()):
                raise ValueError(
                    "global units of this featurizer need one cell volume for "
                    "structures that are not periodic in all directions; the "
                    f"training structures have {sorted(set(volumes.tolist()))}"
                )
        return GlobalDomain(int(counts[0]), volume)

    def check(self, batch: Batch) -> None:
        counts = _n_atoms(batch)
        if bool((counts != self.n_atoms).any()):
            raise ValueError(
                f"global units were trained on {self.n_atoms} atoms; cannot "
                f"predict for {sorted(set(counts.int().tolist()))}"
            )
        volumes = _volumes(batch)[~_periodic(batch)]
        if len(volumes) == 0:
            return
        if self.volume is None:
            raise ValueError(
                "global units were trained on periodic structures only; cannot "
                "predict for a structure that is not periodic in all directions"
            )
        if bool(((volumes - self.volume).abs() > VOLUME_RTOL * self.volume).any()):
            raise ValueError(
                f"global units were trained on non-periodic structures of cell "
                f"volume {self.volume} Å³; cannot predict for "
                f"{sorted(set(volumes.tolist()))}"
            )


@dataclass(frozen=True)
class TrainingData:
    """The labelled training structures, their units and labels, computed once."""

    batch: Batch
    units: Units
    energy: torch.Tensor
    n_atoms: torch.Tensor


def _labelled(train: Batch) -> Batch:
    labelled = torch.as_tensor(train.has_energy, dtype=torch.bool).reshape(-1)
    n_graphs = int(train.cell.shape[0])
    if int(labelled.sum()) < 2:
        raise ValueError(
            f"at least two structures with energy labels are needed, got "
            f"{int(labelled.sum())} of {n_graphs}"
        )
    if bool(labelled.all()):
        return train
    graphs = [train.get_example(int(k)) for k in labelled.nonzero().reshape(-1)]
    return Batch.from_data_list(graphs)


def _training_data(model: GPModel, train: Batch) -> TrainingData:
    batch = _labelled(train)
    if _fixed_size(model.featurizer, model.units):
        GlobalDomain.of(batch)
    with torch.no_grad():
        units = model.units(model.featurizer, batch, batch.pos, batch.cell)
    return TrainingData(
        batch,
        units.detach(),
        torch.as_tensor(batch.energy, dtype=torch.float64).reshape(-1),
        _n_atoms(batch),
    )


# --- The marginal likelihood --------------------------------------------------


def _describe(model: GPModel) -> str:
    return ", ".join(
        f"{name}={h.value.detach().tolist()}" for name, h in model.hyperparameters()
    )


def _cholesky(k: torch.Tensor, model: GPModel) -> torch.Tensor:
    factor: torch.Tensor
    factor, info = torch.linalg.cholesky_ex(k)
    if int(info) != 0:
        raise CholeskyError(
            "the training covariance is not positive definite (Cholesky failed "
            f"at row {int(info)}; smallest diagonal entry "
            f"{float(k.diagonal().min()):.3e}) at hyperparameters {_describe(model)}"
        )
    return factor


@dataclass(frozen=True)
class Solution:
    residuals: torch.Tensor
    factor: torch.Tensor
    whitened: torch.Tensor  # L⁻¹ r


def _solve(model: GPModel, data: TrainingData) -> Solution:
    batch = data.batch
    k = segment_rows(
        segment_rows(
            model.kernel(
                data.units.features,
                data.units.species,
                data.units.features,
                data.units.species,
            ),
            data.units,
        ).T,
        data.units,
    ).T
    extra = mean_covariance(model.mean, batch, batch)
    if extra is not None:
        k = k + extra
    k = k + torch.diag(model.noise.energy.variance(data.n_atoms))
    m = model.mean(batch, batch.pos.detach(), batch.cell.detach())
    r = data.energy - m
    factor = _cholesky(k, model)
    whitened = torch.linalg.solve_triangular(factor, r[:, None], upper=False)
    return Solution(r, factor, whitened.reshape(-1))


def _log_marginal_likelihood(model: GPModel, data: TrainingData) -> torch.Tensor:
    solution = _solve(model, data)
    n = len(data.energy)
    return (
        -0.5 * (solution.whitened**2).sum()
        - solution.factor.diagonal().log().sum()
        - 0.5 * n * LOG_2PI
    )


def _check_resolved(model: GPModel) -> None:
    pending = [name for name, h in model.hyperparameters() if not h.resolved]
    if pending:
        raise RuntimeError(
            f"hyperparameters {pending} are not resolved: fit the model first"
        )


# --- Optimization ---------------------------------------------------------------


def _values(model: GPModel) -> dict[str, torch.Tensor]:
    return {name: h.value.detach().clone() for name, h in model.hyperparameters()}


def _raws(model: GPModel) -> dict[str, torch.Tensor]:
    return {name: h.raw.detach().clone() for name, h in model.hyperparameters()}


def _bound_hits(model: GPModel) -> tuple[str, ...]:
    hits = []
    for name, h in model.hyperparameters():
        log_theta = h.value.detach().log()
        lo, hi = (b.log() for b in h.bounds)
        near = ((log_theta - lo) <= BOUND_HIT) | ((hi - log_theta) <= BOUND_HIT)
        if bool((near & ~h.fixed).any()):
            hits.append(name)
    return tuple(hits)


def _free(model: GPModel) -> list[Hyperparameter]:
    return [h for _, h in model.hyperparameters() if not bool(h.fixed.all())]


def _run_start(
    model: GPModel, data: TrainingData, settings: OptimizationSettings
) -> tuple[float, int, StopReason]:
    """One L-BFGS run from the current hyperparameters, in place."""
    free = _free(model)
    raws = [h.raw for h in free]
    n = len(data.energy)
    if not raws:
        return float(_log_marginal_likelihood(model, data)), 0, "converged"
    max_eval = settings.max_iter * 5 // 4
    optimizer = torch.optim.LBFGS(
        raws,
        lr=1.0,
        max_iter=settings.max_iter,
        max_eval=max_eval,
        tolerance_grad=settings.tolerance_grad,
        tolerance_change=settings.tolerance_change,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = -_log_marginal_likelihood(model, data) / n
        loss.backward()  # type: ignore[no-untyped-call]  # unannotated in torch
        for h in free:
            if h.raw.grad is not None:
                h.raw.grad[h.fixed] = 0.0
        return loss

    try:
        # torch's LBFGS.step is unannotated.
        optimizer.step(closure)  # type: ignore[no-untyped-call]
    except CholeskyError:
        state = optimizer.state[raws[0]]
        return -math.inf, int(state.get("n_iter", 0)), "failed"
    state = optimizer.state[raws[0]]
    iterations = int(state.get("n_iter", 0))
    evaluations = int(state.get("func_evals", 0))
    try:
        with torch.no_grad():
            lml = float(_log_marginal_likelihood(model, data))
    except CholeskyError:
        return -math.inf, iterations, "failed"
    if not math.isfinite(lml):
        return -math.inf, iterations, "failed"
    stopped_early = iterations < settings.max_iter and evaluations < max_eval
    return lml, iterations, "converged" if stopped_early else "max_iter"


def _optimize(
    model: GPModel, data: TrainingData, settings: OptimizationSettings
) -> OptimizationReport:
    generator = torch.Generator().manual_seed(settings.seed)
    hyperparameters = list(model.hyperparameters())
    starts: list[StartReport] = []
    raws: list[dict[str, torch.Tensor]] = []
    for start in range(1 + settings.restarts):
        if start > 0:
            for _, h in hyperparameters:
                draw = torch.rand(h.raw.shape, generator=generator, dtype=torch.float64)
                h.set_raw_from_unit(draw, ~h.fixed)
        initial = _values(model)
        lml, iterations, reason = _run_start(model, data, settings)
        raws.append(_raws(model))
        starts.append(
            StartReport(
                initial=initial,
                final=_values(model),
                log_marginal_likelihood=lml,
                iterations=iterations,
                reason=reason,
                bound_hits=() if reason == "failed" else _bound_hits(model),
            )
        )
    best = max(range(len(starts)), key=lambda k: starts[k].log_marginal_likelihood)
    if starts[best].reason == "failed":
        raise RuntimeError(
            f"every one of the {len(starts)} optimizer starts failed: the training "
            "covariance was not positive definite"
        )
    with torch.no_grad():
        for name, h in hyperparameters:
            h.raw.copy_(raws[best][name])
    return OptimizationReport(tuple(starts), best)


# --- Inference --------------------------------------------------------------------


class ExactInference:
    """Exact GP inference on energy observations."""

    def __init__(self, settings: OptimizationSettings | None = None) -> None:
        self.settings = OptimizationSettings() if settings is None else settings

    def log_marginal_likelihood(self, model: GPModel, train: Batch) -> torch.Tensor:
        """log p(y) (@eq-lml) at the model's current hyperparameters, a scalar
        differentiable in their raw parameters. The mean must be fitted and the
        hyperparameters resolved (by an earlier `fit`), else RuntimeError.
        RuntimeError if the Cholesky factorization fails."""
        _check_resolved(model)
        return _log_marginal_likelihood(model, _training_data(model, train))

    def fit(
        self, model: GPModel, train: Batch, optimize: bool = True
    ) -> ExactPosterior:
        """Fit the mean, resolve "auto" hyperparameters, optimize them in place
        if `optimize`, and condition on the labelled structures of `train`.

        ValueError for invalid training data; RuntimeError if every start of
        the optimizer fails."""
        data = _training_data(model, train)
        batch = data.batch
        model.mean.fit(batch)
        with torch.no_grad():
            residuals = data.energy - model.mean(
                batch, batch.pos.detach(), batch.cell.detach()
            )
        model.kernel.resolve_auto(data.units, residuals)
        model.noise.energy.resolve_auto(residuals, data.n_atoms)
        _check_resolved(model)
        report = _optimize(model, data, self.settings) if optimize else None
        return ExactPosterior(model, data, report)


class ExactPosterior:
    """The exact GP conditioned on energies. Immutable.

    Holds snapshots of the model components, the support units and coefficients,
    and the optimization report (None when fitted without optimization).
    """

    featurizer: Featurizer
    units: Aggregation
    kernel: Kernel
    mean: Mean
    noise: Noise
    support: Units
    coefficients: torch.Tensor
    report: OptimizationReport | None

    def __init__(
        self,
        model: GPModel,
        data: TrainingData,
        report: OptimizationReport | None,
    ) -> None:
        self.featurizer = (
            _frozen(model.featurizer)
            if isinstance(model.featurizer, torch.nn.Module)
            else copy.deepcopy(model.featurizer)
        )
        self.units = copy.deepcopy(model.units)
        self.kernel = _frozen(model.kernel)
        self.mean = _frozen(model.mean)
        self.noise = _frozen(model.noise)
        self.report = report
        self._domain = (
            GlobalDomain.of(data.batch)
            if _fixed_size(self.featurizer, self.units)
            else None
        )
        frozen = GPModel(
            self.featurizer, self.units, self.kernel, self.mean, self.noise
        )
        with torch.no_grad():
            solution = _solve(frozen, data)
            alpha = torch.linalg.solve_triangular(
                solution.factor.T, solution.whitened[:, None], upper=True
            ).reshape(-1)
        self._factor = solution.factor
        self._alpha = alpha
        self.support = Units(
            data.units.features.clone(),
            data.units.weight.clone(),
            data.units.graph.clone(),
            data.units.species.clone(),
            data.units.n_graphs,
        )
        # β_U = Wᵀα: the coefficient of each support unit.
        self.coefficients = data.units.weight * alpha[data.units.graph]
        with torch.no_grad():
            basis = self.mean.basis(data.batch)
            self._basis = None if basis is None else basis.detach().clone()

    def _check(self, batch: Batch) -> None:
        if self._domain is not None:
            self._domain.check(batch)

    def _units(self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor) -> Units:
        return self.units(self.featurizer, batch, pos, cell)

    def _support_cross(self, units: Units) -> torch.Tensor:
        """K(U*, U), (U*, U)."""
        s = self.support
        k: torch.Tensor = self.kernel(
            units.features, units.species, s.features, s.species
        )
        return k

    def __call__(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Posterior mean energies (@eq-mean), shape (n_graphs,)."""
        self._check(batch)
        units = self._units(batch, pos, cell)
        latent = segment_rows(
            (self._support_cross(units) @ self.coefficients)[:, None], units
        ).reshape(-1)
        energy: torch.Tensor = self.mean(batch, pos, cell) + latent
        basis = self.mean.basis(batch)
        if basis is not None and self._basis is not None:
            weights = self.mean.basis_covariance() @ (self._basis.T @ self._alpha)
            energy = energy + basis @ weights
        return energy

    def _projection(self, batch: Batch, units: Units) -> torch.Tensor:
        """V = L⁻¹ (W K(U, U*) W*ᵀ + Φ B Φ*ᵀ), (n, n*)."""
        k = segment_rows(self._support_cross(units).T, self.support)  # (n, U*)
        cross = segment_rows(k.T, units).T  # (n, n*)
        basis = self.mean.basis(batch)
        if basis is not None and self._basis is not None:
            cross = cross + self._basis @ self.mean.basis_covariance() @ basis.T
        projection: torch.Tensor = torch.linalg.solve_triangular(
            self._factor, cross, upper=False
        )
        return projection

    def energy_cross_covariance(
        self,
        batch: Batch,
        pos1: torch.Tensor,
        cell1: torch.Tensor,
        pos2: torch.Tensor,
        cell2: torch.Tensor,
        diagonal: bool = False,
    ) -> torch.Tensor:
        """Posterior covariance of the latent energies at two geometries
        (@eq-cov): (n_graphs, n_graphs), or its diagonal (n_graphs,)."""
        self._check(batch)
        units1 = self._units(batch, pos1, cell1)
        units2 = self._units(batch, pos2, cell2)
        prior = prior_cross_covariance(
            self.kernel, self.mean, units1, units2, batch, diagonal
        )
        v1 = self._projection(batch, units1)
        v2 = self._projection(batch, units2)
        if diagonal:
            return prior - (v1 * v2).sum(0)
        return prior - v1.T @ v2

    def energy_covariance(self, batch: Batch) -> torch.Tensor:
        """@eq-cov at the batch's own geometry, (n_graphs, n_graphs)."""
        pos, cell = batch.pos.detach(), batch.cell.detach()
        with torch.no_grad():
            return self.energy_cross_covariance(batch, pos, cell, pos, cell)

    def noise_variance(self, batch: Batch) -> torch.Tensor:
        """σ² ν(N_s), shape (n_graphs,)."""
        with torch.no_grad():
            return self.noise.energy.variance(_n_atoms(batch))

    def predict(
        self,
        batch: Batch,
        forces: bool = True,
        stress: bool = False,
        energy_std: bool = True,
        energy_std_gradient: bool = False,
        forces_covariance: bool = False,
    ) -> dict[str, torch.Tensor]:
        """ "energy", and as requested "forces", "stress", "energy_std",
        "energy_std_gradient", "forces_covariance" and "forces_std"."""
        self._check(batch)
        results = energy_and_derivatives(self, batch, forces=forces, stress=stress)
        covariance = self.energy_cross_covariance
        if energy_std:
            results["energy_std"] = uncertainty.energy_std(covariance, batch)
        if energy_std_gradient:
            results["energy_std_gradient"] = uncertainty.energy_std_gradient(
                covariance, batch
            )
        if forces_covariance:
            block = uncertainty.forces_covariance(covariance, batch)
            results["forces_covariance"] = block
            results["forces_std"] = block.diagonal(dim1=1, dim2=2).clamp_min(0).sqrt()
        return {key: value.detach() for key, value in results.items()}


def _frozen[M: torch.nn.Module](module: M) -> M:
    copied = copy.deepcopy(module)
    for parameter in copied.parameters():
        parameter.requires_grad_(False)
    return copied
