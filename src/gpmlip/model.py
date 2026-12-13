"""The GP prior: featurizer, units, kernel, mean and noise.

See docs/theory/02_exact_gp_energies.qmd, section "GPModel".
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn
from torch_geometric.data import Batch

from gpmlip.featurizers import Featurizer
from gpmlip.hyperparameters import Hyperparameter
from gpmlip.kernels import Kernel
from gpmlip.means import Mean
from gpmlip.noise import Noise
from gpmlip.units import Aggregation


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
        raise NotImplementedError

    def hyperparameters(self) -> Iterator[tuple[str, Hyperparameter]]:
        """The named hyperparameters of kernel, mean and noise, fixed or not."""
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
        """Prior covariance of the energies of `batch` at two geometries:
        (n_graphs, n_graphs), or its diagonal (n_graphs,)."""
        raise NotImplementedError
