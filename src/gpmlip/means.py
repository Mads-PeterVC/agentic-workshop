"""Prior means of the energy.

See docs/theory/02_exact_gp_energies.qmd, section "Means".
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch_geometric.data import Batch


class Mean(nn.Module):
    """A prior mean of the energy, m_s; an EnergyFunction.

    `fit` is called once per fit, with the labelled training structures, before
    hyperparameter optimization. `basis` and `basis_covariance` give the mean's
    own prior covariance Φ B Φᵀ, or None for a mean without one. The mean's
    Hyperparameters are optimized with the rest of the model's.
    """

    def fit(self, batch: Batch) -> None:
        return None

    def forward(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """m_s, shape (n_graphs,)."""
        raise NotImplementedError

    def basis(self, batch: Batch) -> torch.Tensor | None:
        """Φ, shape (n_graphs, p), independent of positions; None by default."""
        return None

    def basis_covariance(self) -> torch.Tensor:
        """B, shape (p, p)."""
        raise NotImplementedError


class ZeroMean(Mean):
    """m_s = 0."""


class CompositionMean(Mean):
    """m_s = n_sᵀβ, β the minimum-norm least-squares fit to the training
    energies (`coefficients`, one per species), fixed after `fit`.

    Raises ValueError for a composition outside the row space of the training
    compositions, including a species absent from the training data.
    """

    coefficients: torch.Tensor

    def __init__(self, species: Sequence[int]) -> None:
        super().__init__()
        raise NotImplementedError
