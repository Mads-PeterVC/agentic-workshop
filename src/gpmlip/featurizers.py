"""Featurizers: from a batch of graphs to features per atom.

See docs/theory/01_valle_oganov.qmd.
"""

from __future__ import annotations

from collections.abc import Sequence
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

    def global_features(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Global features, shape (n_graphs, dim_global)."""
        ...


class ValleOganov:
    """Valle–Oganov fingerprint, atomic and global (agox's `Fingerprint`).

    Distances in Å, angles in radians. `eta_atomic` is in Å⁻³.
    """

    def __init__(
        self,
        species: Sequence[int],
        r_radial: float = 6.0,
        bin_width: float = 0.2,
        sigma_radial: float = 0.2,
        r_angular: float = 4.0,
        n_angular_bins: int = 30,
        sigma_angular: float = 0.2,
        gamma: float = 2.0,
        eta: float = 20.0,
        eta_atomic: float = 1.0,
        n_sigma: float = 4.0,
    ) -> None:
        raise NotImplementedError

    @property
    def species(self) -> tuple[int, ...]:
        raise NotImplementedError

    @property
    def cutoff(self) -> float:
        raise NotImplementedError

    @property
    def dim(self) -> int:
        raise NotImplementedError

    @property
    def dim_global(self) -> int:
        raise NotImplementedError

    @property
    def n_radial_bins(self) -> int:
        raise NotImplementedError

    @property
    def radial_slices(self) -> dict[int, slice]:
        """Atomic radial blocks, by neighbour species."""
        raise NotImplementedError

    @property
    def angular_slices(self) -> dict[tuple[int, int], slice]:
        """Atomic angular blocks, by neighbour species pair (B <= C)."""
        raise NotImplementedError

    @property
    def global_radial_slices(self) -> dict[tuple[int, int], slice]:
        """Global radial blocks, by species pair (A <= B)."""
        raise NotImplementedError

    @property
    def global_angular_slices(self) -> dict[tuple[int, int, int], slice]:
        """Global angular blocks, by centre species A and pair (B <= C)."""
        raise NotImplementedError

    def __call__(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError

    def global_features(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError
