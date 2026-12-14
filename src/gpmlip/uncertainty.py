"""Uncertainties from an energy cross-covariance function.

Generic: the same code serves the prior and every posterior type. See
docs/theory/02_exact_gp_energies.qmd, section "Uncertainties".
"""

from __future__ import annotations

from typing import Protocol

import torch
from torch_geometric.data import Batch

from gpmlip.graph import atom_graph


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
    with torch.no_grad():
        pos, cell = batch.pos.detach(), batch.cell.detach()
        variance = covariance(batch, pos, cell, pos, cell, diagonal=True)
    return variance.clamp_min(0).sqrt()


@torch.enable_grad()
def energy_std_gradient(covariance: CrossCovariance, batch: Batch) -> torch.Tensor:
    """∂σ_E/∂r, shape (n_atoms, 3); zero where σ_E = 0."""
    pos = batch.pos.detach().clone().requires_grad_(True)
    cell = batch.cell.detach()
    variance = covariance(batch, pos, cell, pos, cell, diagonal=True)
    if not variance.requires_grad:
        return torch.zeros_like(pos)
    (gradient,) = torch.autograd.grad(variance.sum(), pos, allow_unused=True)
    if gradient is None:
        return torch.zeros_like(pos)
    std = variance.detach().clamp_min(0).sqrt()[atom_graph(batch)]
    # ∂σ/∂r = (∂σ²/∂r) / 2σ, and zero rather than a division by zero at σ = 0.
    safe = torch.where(std > 0, 2 * std, torch.ones_like(std))
    return torch.where(std[:, None] > 0, gradient / safe[:, None], 0.0)


def _local_index(batch: Batch) -> torch.Tensor:
    """The index of each atom within its structure."""
    graph = atom_graph(batch)
    n_graphs = int(batch.cell.shape[0])
    counts = torch.bincount(graph, minlength=n_graphs)
    first = torch.cumsum(counts, 0) - counts
    return torch.arange(len(graph)) - first[graph]


@torch.enable_grad()
def forces_covariance(covariance: CrossCovariance, batch: Batch) -> torch.Tensor:
    """Covariance of each atom's force (@eq-force-cov), shape (n_atoms, 3, 3)."""
    cell = batch.cell.detach()
    pos1 = batch.pos.detach().clone().requires_grad_(True)
    pos2 = batch.pos.detach().clone().requires_grad_(True)
    n_atoms = pos1.shape[0]
    out = torch.zeros(n_atoms, 3, 3, dtype=pos1.dtype)
    kappa = covariance(batch, pos1, cell, pos2, cell, diagonal=True)
    if not kappa.requires_grad:
        return out
    (first,) = torch.autograd.grad(
        kappa.sum(), pos1, create_graph=True, allow_unused=True
    )
    if first is None or not first.requires_grad:
        return out
    local = _local_index(batch)
    # Structures do not interact: one backward pass per (local atom, c)
    # serves that atom of every structure, and returns its whole row.
    for i in range(int(local.max()) + 1 if n_atoms else 0):
        atoms = (local == i).nonzero().reshape(-1)
        for c in range(3):
            (row,) = torch.autograd.grad(
                first[atoms, c].sum(), pos2, retain_graph=True, allow_unused=True
            )
            if row is not None:
                out[atoms, c, :] = row[atoms].detach()
    return out
