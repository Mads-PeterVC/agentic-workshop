"""Targets, means and noise in observation row order."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Batch

from gpmlip.graph import atom_graph
from gpmlip.means import Mean
from gpmlip.noise import Noise


def atom_counts(batch: Batch) -> torch.Tensor:
    return torch.bincount(atom_graph(batch), minlength=int(batch.cell.shape[0])).to(
        torch.float64
    )


@dataclass(frozen=True)
class EnergyObservations:
    """One row per labelled structure, in original graph order."""

    batch: Batch
    targets: torch.Tensor
    n_atoms: torch.Tensor

    @classmethod
    def from_batch(cls, batch: Batch, *, minimum: int) -> EnergyObservations:
        labelled = torch.as_tensor(batch.has_energy, dtype=torch.bool).reshape(-1)
        count = int(labelled.sum())
        if count < minimum:
            raise ValueError(
                f"at least {minimum} structures with energy labels are needed, "
                f"got {count} of {len(labelled)}"
            )
        if not bool(labelled.all()):
            batch = Batch.from_data_list(
                [batch.get_example(i) for i in labelled.nonzero().flatten().tolist()]
            )
        targets = torch.as_tensor(batch.energy, dtype=torch.float64).reshape(-1)
        return cls(batch, targets, atom_counts(batch))

    def residuals(self, mean: Mean) -> torch.Tensor:
        batch = self.batch
        predicted: torch.Tensor = mean(batch, batch.pos.detach(), batch.cell.detach())
        return self.targets - predicted

    def noise_variance(self, noise: Noise) -> torch.Tensor:
        return noise.energy.variance(self.n_atoms)
