"""The GP prior: featurizer, units, kernel, mean and noise.

See docs/theory/02_exact_gp_energies.qmd, section "GPModel".
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn
from torch_geometric.data import Batch

from gpmlip._covariance import (
    DIAGONAL_CHUNK_UNITS,
    mean_covariance,
    prior_cross_covariance,
    segment_rows,
    weighted_cross,
    weighted_cross_diagonal,
)
from gpmlip.featurizers import Featurizer
from gpmlip.hyperparameters import Hyperparameter
from gpmlip.kernels import Kernel
from gpmlip.means import CompositionMean, Mean
from gpmlip.noise import Noise
from gpmlip.units import Aggregation

__all__ = [
    "DIAGONAL_CHUNK_UNITS",
    "GPModel",
    "mean_covariance",
    "prior_cross_covariance",
    "segment_rows",
    "weighted_cross",
    "weighted_cross_diagonal",
]


class GPModel(nn.Module):
    """The prior and nothing else. Mutable: its hyperparameters are its state.

    `mean` defaults to CompositionMean(featurizer.species), `noise` to
    Noise(), per-atom energy noise.
    """

    featurizer: Featurizer
    units: Aggregation
    kernel: Kernel
    mean: Mean
    noise: Noise

    def __init__(
        self,
        featurizer: Featurizer,
        units: Aggregation,
        kernel: Kernel,
        mean: Mean | None = None,
        noise: Noise | None = None,
    ) -> None:
        super().__init__()
        self.featurizer = featurizer
        self.units = units
        self.kernel = kernel
        self.mean = CompositionMean(featurizer.species) if mean is None else mean
        self.noise = Noise() if noise is None else noise

    def hyperparameters(self) -> Iterator[tuple[str, Hyperparameter]]:
        """The named hyperparameters of kernel, mean and noise, fixed or not."""
        seen: set[int] = set()
        for prefix, module in (
            ("kernel", self.kernel),
            ("mean", self.mean),
            ("noise", self.noise),
        ):
            for name, child in module.named_modules(prefix=prefix):
                if isinstance(child, Hyperparameter) and id(child) not in seen:
                    seen.add(id(child))
                    yield name, child

    def energy_cross_covariance(
        self,
        batch: Batch,
        pos1: torch.Tensor,
        cell1: torch.Tensor,
        pos2: torch.Tensor,
        cell2: torch.Tensor,
        diagonal: bool = False,
    ) -> torch.Tensor:
        """Prior covariance of the energies of `batch` at two geometries:
        (n_graphs, n_graphs), or its diagonal (n_graphs,)."""
        units1 = self.units(self.featurizer, batch, pos1, cell1)
        units2 = self.units(self.featurizer, batch, pos2, cell2)
        return prior_cross_covariance(
            self.kernel, self.mean, units1, units2, batch, batch, diagonal=diagonal
        )
