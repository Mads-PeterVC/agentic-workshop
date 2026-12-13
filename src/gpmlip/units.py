"""Aggregation of atomic features into units: global, species or atomic.

See docs/theory/02_exact_gp_energies.qmd, section "Units".
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Batch

from gpmlip.featurizers import Featurizer, GlobalFeaturizer
from gpmlip.graph import atom_graph

MAX_ATOMIC_NUMBER = 118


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

    def select(self, keep: torch.Tensor) -> Units:
        """The units of the graphs in the boolean mask `keep` (n_graphs,),
        with the graphs renumbered in order."""
        new_index = torch.cumsum(keep.to(torch.int64), 0) - 1
        mask = keep[self.graph]
        return Units(
            self.features[mask],
            self.weight[mask],
            new_index[self.graph[mask]],
            self.species[mask],
            int(keep.sum()),
        )

    def detach(self) -> Units:
        return Units(
            self.features.detach(),
            self.weight.detach(),
            self.graph,
            self.species,
            self.n_graphs,
        )


def n_graphs_of(batch: Batch) -> int:
    return int(batch.cell.shape[0])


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

    def __call__(
        self,
        featurizer: Featurizer,
        batch: Batch,
        pos: torch.Tensor,
        cell: torch.Tensor,
    ) -> Units:
        if not isinstance(featurizer, GlobalFeaturizer):
            raise TypeError(
                f"global units need a GlobalFeaturizer, got {type(featurizer)}"
            )
        features = featurizer.global_features(batch, pos, cell)
        n = n_graphs_of(batch)
        return Units(
            features,
            torch.ones(n, dtype=features.dtype),
            torch.arange(n),
            torch.zeros(n, dtype=torch.int64),
            n,
        )


class SpeciesUnits(Aggregation):
    """One unit per species present in a structure: the mean of its atoms'
    features, weight the number of those atoms, species its atomic number."""

    def __call__(
        self,
        featurizer: Featurizer,
        batch: Batch,
        pos: torch.Tensor,
        cell: torch.Tensor,
    ) -> Units:
        x = featurizer(batch, pos, cell)
        graph = atom_graph(batch)
        numbers = torch.as_tensor(batch.numbers, dtype=torch.int64)
        stride = MAX_ATOMIC_NUMBER + 1
        # Sorted keys order the units by graph, then by atomic number.
        keys, inverse, counts = torch.unique(
            graph * stride + numbers, return_inverse=True, return_counts=True
        )
        sums = torch.zeros(len(keys), x.shape[1], dtype=x.dtype).index_add(
            0, inverse, x
        )
        weight = counts.to(x.dtype)
        return Units(
            sums / weight[:, None],
            weight,
            keys // stride,
            keys % stride,
            n_graphs_of(batch),
        )


class AtomicUnits(Aggregation):
    """One unit per atom: its features, weight 1, species its atomic number."""

    def __call__(
        self,
        featurizer: Featurizer,
        batch: Batch,
        pos: torch.Tensor,
        cell: torch.Tensor,
    ) -> Units:
        x = featurizer(batch, pos, cell)
        return Units(
            x,
            torch.ones(x.shape[0], dtype=x.dtype),
            atom_graph(batch),
            torch.as_tensor(batch.numbers, dtype=torch.int64),
            n_graphs_of(batch),
        )
