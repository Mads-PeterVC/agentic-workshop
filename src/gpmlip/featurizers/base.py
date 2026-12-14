"""Interfaces for differentiable atomic and global features."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch_geometric.data import Batch


@runtime_checkable
class Featurizer(Protocol):
    """Atomic features computed from edge vectors, differentiable by autograd."""

    @property
    def species(self) -> tuple[int, ...]:
        """Sorted atomic numbers the featurizer accepts."""
        ...

    @property
    def cutoff(self) -> float:
        """Longest edge the featurizer needs, in Å."""
        ...

    @property
    def dim(self) -> int:
        """Length of the atomic feature vectors."""
        ...

    def __call__(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Atomic features, shape (n_atoms, dim)."""
        ...


@runtime_checkable
class GlobalFeaturizer(Featurizer, Protocol):
    """A featurizer that also has one feature vector per structure."""

    @property
    def dim_global(self) -> int:
        """Length of the global feature vectors."""
        ...

    @property
    def global_fixed_size(self) -> bool:
        """Whether global features are comparable only across structures with
        the same number of atoms and, for structures not periodic in all three
        directions, the same cell volume."""
        ...

    def global_features(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Global features, shape (n_graphs, dim_global)."""
        ...
