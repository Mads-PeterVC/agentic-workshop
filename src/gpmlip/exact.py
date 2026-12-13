"""Exact inference: marginal likelihood, optimization and the exact posterior.

See docs/theory/02_exact_gp_energies.qmd, sections "ExactInference",
"ExactPosterior" and "Optimization".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch_geometric.data import Batch

from gpmlip.featurizers import Featurizer
from gpmlip.kernels import Kernel
from gpmlip.means import Mean
from gpmlip.model import GPModel
from gpmlip.noise import Noise
from gpmlip.units import Aggregation, Units

StopReason = Literal["converged", "max_iter", "failed"]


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


class ExactInference:
    """Exact GP inference on energy observations."""

    def __init__(self, settings: OptimizationSettings | None = None) -> None:
        raise NotImplementedError

    def log_marginal_likelihood(self, model: GPModel, train: Batch) -> torch.Tensor:
        """log p(y) (@eq-lml) at the model's current hyperparameters, a scalar
        differentiable in their raw parameters. The mean must be fitted and the
        hyperparameters resolved (by an earlier `fit`), else RuntimeError.
        RuntimeError if the Cholesky factorization fails."""
        raise NotImplementedError

    def fit(
        self, model: GPModel, train: Batch, optimize: bool = True
    ) -> ExactPosterior:
        """Fit the mean, resolve "auto" hyperparameters, optimize them in place
        if `optimize`, and condition on the labelled structures of `train`.

        ValueError for invalid training data; RuntimeError if every start of
        the optimizer fails."""
        raise NotImplementedError


class ExactPosterior:
    """The exact GP conditioned on energies. Immutable.

    Holds frozen copies of kernel, mean and noise, the featurizer and the
    aggregation by reference, the support units and their coefficients, and
    the optimization report (None when fitted without optimization).
    """

    featurizer: Featurizer
    units: Aggregation
    kernel: Kernel
    mean: Mean
    noise: Noise
    support: Units
    coefficients: torch.Tensor
    report: OptimizationReport | None

    def __call__(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Posterior mean energies (@eq-mean), shape (n_graphs,)."""
        raise NotImplementedError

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
        raise NotImplementedError

    def energy_covariance(self, batch: Batch) -> torch.Tensor:
        """@eq-cov at the batch's own geometry, (n_graphs, n_graphs)."""
        raise NotImplementedError

    def noise_variance(self, batch: Batch) -> torch.Tensor:
        """σ² ν(N_s), shape (n_graphs,)."""
        raise NotImplementedError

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
        raise NotImplementedError
