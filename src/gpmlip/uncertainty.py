"""Uncertainties from an energy cross-covariance function.

Generic: the same code serves the prior and every posterior type. See
docs/theory/02_exact_gp_energies.qmd, section "Uncertainties".
"""

from __future__ import annotations

from typing import Protocol

import torch
from torch_geometric.data import Batch


class CrossCovariance(Protocol):
    """κ(r1, r2) of the energies of a batch at two geometries."""

    def __call__(
        self,
        batch: Batch,
        pos1: torch.Tensor,
        cell1: torch.Tensor,
        pos2: torch.Tensor,
        cell2: torch.Tensor,
        diagonal: bool = False,
    ) -> torch.Tensor: ...


def energy_std(covariance: CrossCovariance, batch: Batch) -> torch.Tensor:
    """σ_E = sqrt(max(κ_ss, 0)), shape (n_graphs,)."""
    raise NotImplementedError


def energy_std_gradient(covariance: CrossCovariance, batch: Batch) -> torch.Tensor:
    """∂σ_E/∂r, shape (n_atoms, 3); zero where σ_E = 0."""
    raise NotImplementedError


def forces_covariance(covariance: CrossCovariance, batch: Batch) -> torch.Tensor:
    """Covariance of each atom's force (@eq-force-cov), shape (n_atoms, 3, 3)."""
    raise NotImplementedError
