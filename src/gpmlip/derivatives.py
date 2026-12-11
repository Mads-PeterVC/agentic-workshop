"""Energies, forces and stress by automatic differentiation.

Specified in docs/theory/00_formulation.qmd, section "Positions and cell reach
models in one place".
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch_geometric.data import Batch

EnergyFunction = Callable[[Batch, torch.Tensor, torch.Tensor], torch.Tensor]
"""An energy model: (batch, pos, cell) -> energies of shape (n_graphs,)."""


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
    raise NotImplementedError
