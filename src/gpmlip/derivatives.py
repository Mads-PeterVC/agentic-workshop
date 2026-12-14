"""Energies, forces and stress by automatic differentiation.

Specified in docs/theory/00_formulation.qmd, section "Positions and cell reach
models in one place".
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch_geometric.data import Batch

from gpmlip.graph import atom_graph

EnergyFunction = Callable[[Batch, torch.Tensor, torch.Tensor], torch.Tensor]
"""An energy model: (batch, pos, cell) -> energies of shape (n_graphs,)."""

SINGULAR_VOLUME = 1e-10  # relative to the product of the cell vector lengths


@torch.enable_grad()
def energy_and_derivatives(
    energy_fn: EnergyFunction,
    batch: Batch,
    forces: bool = True,
    stress: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluate `energy_fn` on `batch` and differentiate it.

    Returns "energy" (n_graphs,), and when requested "forces" (n_atoms, 3),
    F = -dE/dr, and "stress" (n_graphs, 3, 3), sigma = (1/V) dE/d(strain) with
    ASE's sign. Raises ValueError if stress is requested for a graph with a
    singular cell.
    """
    if not forces and not stress:
        with torch.no_grad():
            energy = energy_fn(batch, batch.pos.detach(), batch.cell.detach())
            return {"energy": energy.detach()}

    pos = batch.pos.detach().clone().requires_grad_(forces)
    cell = batch.cell.detach().clone()
    inputs = [pos] if forces else []

    if stress:
        volume = torch.linalg.det(cell).abs()
        scale = cell.norm(dim=2).prod(dim=1)
        if bool((volume <= SINGULAR_VOLUME * scale).any()):
            raise ValueError("stress is defined only for a non-singular cell")
        # A full 3x3 strain per graph, symmetrized before use (theory post).
        strain = torch.zeros_like(cell, requires_grad=True)
        deformation = torch.eye(3, dtype=cell.dtype) + (strain + strain.mT) / 2
        strained_pos = (pos.unsqueeze(1) @ deformation[atom_graph(batch)]).squeeze(1)
        strained_cell = cell @ deformation
        inputs.append(strain)
        energy = energy_fn(batch, strained_pos, strained_cell)
    else:
        energy = energy_fn(batch, pos, cell)

    results = {"energy": energy.detach()}
    gradients = (
        torch.autograd.grad(energy.sum(), inputs, allow_unused=True)
        if energy.requires_grad
        else (None,) * len(inputs)
    )
    gradients = tuple(
        torch.zeros_like(x) if g is None else g
        for x, g in zip(inputs, gradients, strict=True)
    )
    if forces:
        results["forces"] = -gradients[0]
    if stress:
        results["stress"] = gradients[-1] / volume[:, None, None]
    return results
