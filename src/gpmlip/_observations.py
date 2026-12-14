"""Targets, means and noise in observation row order."""

from __future__ import annotations

from collections.abc import Callable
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


def _select_structures(batch: Batch, keep: torch.Tensor) -> Batch:
    if bool(keep.all()):
        return batch
    return Batch.from_data_list(
        [batch.get_example(i) for i in keep.nonzero().flatten().tolist()]
    )


def _force_mask(batch: Batch) -> torch.Tensor:
    mask = getattr(batch, "force_mask", None)
    if mask is None:
        return torch.zeros(len(batch.pos), dtype=torch.bool, device=batch.pos.device)
    return torch.as_tensor(mask, dtype=torch.bool).flatten()


@dataclass(frozen=True)
class Observations:
    """Labelled scalar rows, with energies first and force components second."""

    batch: Batch
    energy_mask: torch.Tensor
    force_columns: torch.Tensor
    targets: torch.Tensor
    n_atoms: torch.Tensor

    @classmethod
    def from_batch(cls, batch: Batch) -> Observations:
        energies = torch.as_tensor(batch.has_energy, dtype=torch.bool).flatten()
        forces = _force_mask(batch)
        if not bool(forces.any()) and int(energies.sum()) < 2:
            raise ValueError(
                "at least two energy labels are needed without force labels"
            )
        keep = energies.clone()
        keep[atom_graph(batch)[forces]] = True
        batch = _select_structures(batch, keep)
        energies = torch.as_tensor(batch.has_energy, dtype=torch.bool).flatten()
        forces = _force_mask(batch)
        atoms = forces.nonzero().flatten()
        columns = (3 * atoms[:, None] + torch.arange(3, device=atoms.device)).flatten()
        targets = torch.as_tensor(batch.energy, dtype=torch.float64).flatten()[energies]
        if len(columns):
            force_targets = torch.as_tensor(batch.forces, dtype=torch.float64)
            targets = torch.cat((targets, force_targets[forces].flatten()))
        return cls(batch, energies, columns, targets, atom_counts(batch)[energies])

    @property
    def n_energies(self) -> int:
        return len(self.n_atoms)

    def energy_batch(self) -> Batch:
        return _select_structures(self.batch, self.energy_mask)

    def residuals(self, mean: Mean) -> torch.Tensor:
        residuals = self.targets
        if self.n_energies:
            batch = self.energy_batch()
            energy: torch.Tensor = mean(batch, batch.pos.detach(), batch.cell.detach())
            residuals = torch.cat(
                (residuals[: self.n_energies] - energy, residuals[self.n_energies :])
            )
        if len(self.force_columns):
            forces = mean.forces(self.batch).flatten()[self.force_columns]
            residuals = torch.cat(
                (residuals[: self.n_energies], residuals[self.n_energies :] - forces)
            )
        return residuals

    def noise_variance(self, noise: Noise) -> torch.Tensor:
        parts = []
        if self.n_energies:
            parts.append(noise.energy.variance(self.n_atoms))
        if len(self.force_columns):
            assert noise.force is not None
            parts.append(noise.force.variance().expand(len(self.force_columns)))
        return torch.cat(parts)

    def apply(self, energy: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Apply the observation rows to a function whose leading axis is graphs."""
        pos: torch.Tensor = self.batch.pos.detach()
        energy_rows = energy(pos)[self.energy_mask]
        if not len(self.force_columns):
            return energy_rows

        def summed(displacement: torch.Tensor) -> torch.Tensor:
            delta = (
                torch.zeros_like(pos)
                .flatten()
                .index_copy(0, self.force_columns, displacement)
            )
            return energy(pos + delta.reshape_as(pos)).sum(dim=0)

        # Each coordinate changes only its own structure's row.
        displacement = pos.new_zeros(len(self.force_columns))
        jacobian: torch.Tensor = torch.autograd.functional.jacobian(
            summed, displacement, create_graph=True, vectorize=True
        )
        return torch.cat((energy_rows, -jacobian.movedim(-1, 0)))
