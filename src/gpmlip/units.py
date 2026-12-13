"""Aggregation of atomic features into units: global, species or atomic.

See docs/theory/02_exact_gp_energies.qmd, section "Units".
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Batch

from gpmlip.featurizers import Featurizer


@dataclass(frozen=True)
class Units:
    """Units of a batch: features (U, d), weight (U,), and the graph (U,) and
    species label (U,) of each unit, both int64. Species 0 marks global units.
    The units of a structure are contiguous, ordered by graph."""

    features: torch.Tensor
    weight: torch.Tensor
    graph: torch.Tensor
    species: torch.Tensor
    n_graphs: int


class Aggregation:
    """Maps a batch and its atomic features to units, differentiably in `pos`
    and `cell`."""

    def __call__(
        self,
        featurizer: Featurizer,
        batch: Batch,
        pos: torch.Tensor,
        cell: torch.Tensor,
    ) -> Units:
        raise NotImplementedError


class GlobalUnits(Aggregation):
    """One unit per structure from `global_features`, weight 1, species 0.

    The featurizer must be a GlobalFeaturizer (TypeError otherwise)."""


class SpeciesUnits(Aggregation):
    """One unit per species present in a structure: the mean of its atoms'
    features, weight the number of those atoms, species its atomic number."""


class AtomicUnits(Aggregation):
    """One unit per atom: its features, weight 1, species its atomic number."""
