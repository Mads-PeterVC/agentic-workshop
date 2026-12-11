"""Graphs of atomic structures: edges, batches, and conversion from ASE.

Specified in docs/theory/00_formulation.qmd, section "Data model".
"""

from __future__ import annotations

import numpy.typing as npt
import torch
from ase import Atoms
from torch_geometric.data import Batch, Data


# Data comes from torch-geometric, which has no type information, so mypy sees
# it as Any; subclassing it is the documented way to define a graph type.
class StructureGraph(Data):  # type: ignore[misc]
    """The graph of one structure; fields as in the theory post's table."""

    @classmethod
    def from_atoms(
        cls, atoms: Atoms, cutoff: float, prefer_free_energy: bool = True
    ) -> StructureGraph:
        """Build the graph of `atoms` with edges shorter than `cutoff` (Å).

        Labels are read from the attached calculator without triggering a
        calculation; absent or stale labels are masked. The energy label is
        `free_energy` when available and `prefer_free_energy` is true,
        otherwise `energy`.
        """
        raise NotImplementedError

    def to_atoms(self) -> Atoms:
        """Numbers, positions, cell and pbc as ASE `Atoms`; no labels."""
        raise NotImplementedError


def build_edges(
    positions: npt.ArrayLike,
    cell: npt.ArrayLike,
    pbc: npt.ArrayLike,
    cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Edges of one structure: `edge_index` (2, n_edges) and integer `shifts`
    (n_edges, 3), both int64, sorted by `edge_index[0]`, with every edge
    strictly shorter than `cutoff`.

    Raises ValueError for coincident atoms (any edge shorter than 1e-8 Å) and
    for invalid periodic cell vectors.
    """
    raise NotImplementedError


def edge_vectors(batch: Batch, pos: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Displacement vectors d_e = r_j - r_i + S_e C, shape (n_edges, 3).

    `pos` (n_atoms, 3) and `cell` (n_graphs, 3, 3) are passed explicitly so
    that callers can substitute differentiable or strained copies.
    """
    raise NotImplementedError


def check_cutoff(batch: Batch, cutoff: float) -> None:
    """Raise ValueError if any graph in `batch` was built with a cutoff shorter
    than `cutoff`, the cutoff of the consumer calling this."""
    raise NotImplementedError
