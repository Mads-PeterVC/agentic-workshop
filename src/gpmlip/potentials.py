"""Analytic reference potentials.

Specified in docs/theory/00_formulation.qmd, section "Lennard-Jones reference
energy".
"""

from __future__ import annotations

import torch
from torch_geometric.data import Batch

from gpmlip.graph import atom_graph, check_cutoff, edge_vectors


def lennard_jones(
    batch: Batch,
    pos: torch.Tensor,
    cell: torch.Tensor,
    sigma: float,
    epsilon: float,
    r_cut: float,
) -> torch.Tensor:
    """Lennard-Jones energy of each graph, shape (n_graphs,), in eV.

    Pair energies are shifted to zero at `r_cut`, as ASE's `LennardJones`
    with `smooth=False`. Raises ValueError if a graph was built with a cutoff
    shorter than `r_cut`.
    """
    check_cutoff(batch, r_cut)
    r = edge_vectors(batch, pos, cell).norm(dim=1)
    inside = r < r_cut  # this consumer's own cutoff (theory post, B7)
    r = r[inside]

    def u(distance: torch.Tensor | float) -> torch.Tensor:
        s6 = torch.as_tensor((sigma / distance) ** 6, dtype=pos.dtype)
        return 4 * epsilon * (s6**2 - s6)

    # Every pair appears as two directed edges, hence the factor 1/2.
    pair_energy = 0.5 * (u(r) - u(r_cut))
    graph = atom_graph(batch)[batch.edge_index[0][inside]]
    n_graphs = int(batch.cell.shape[0])
    energy = torch.zeros(n_graphs, dtype=pos.dtype)
    return energy.index_add(0, graph, pair_energy)
