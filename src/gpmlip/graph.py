"""Graphs of atomic structures: edges, batches, and conversion from ASE.

Specified in docs/theory/00_formulation.qmd, section "Data model".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress
from matscipy.neighbours import neighbour_list
from torch_geometric.data import Batch, Data

MIN_EDGE_LENGTH = 1e-8  # Å; shorter edges mean coincident atoms
MAX_CONDITION = 1e8  # of the periodic cell vectors, each normalized
MIN_SEARCH_LENGTH = 1.0  # Å; shortest replacement vector for the search cell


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
        positions = np.array(atoms.positions, dtype=np.float64)
        cell = np.array(atoms.cell.array, dtype=np.float64)
        pbc = np.array(atoms.pbc, dtype=bool)
        n_atoms = len(atoms)
        edge_index, shifts = build_edges(positions, cell, pbc, cutoff)
        results = _current_results(atoms)

        energy = results.get("energy")
        if prefer_free_energy and "free_energy" in results:
            energy = results["free_energy"]
        forces = results.get("forces")
        stress = results.get("stress")
        if stress is not None and np.shape(stress) == (6,):
            stress = voigt_6_to_full_3x3_stress(stress)

        return cls(
            numbers=torch.tensor(atoms.numbers, dtype=torch.int64),
            pos=torch.tensor(positions),
            cell=torch.tensor(cell).reshape(1, 3, 3),
            pbc=torch.tensor(pbc).reshape(1, 3),
            cutoff=torch.tensor([cutoff], dtype=torch.float64),
            edge_index=edge_index,
            shifts=shifts,
            energy=_label(energy, (1,)),
            has_energy=torch.tensor([energy is not None]),
            forces=_label(forces, (n_atoms, 3)),
            force_mask=torch.full((n_atoms,), forces is not None),
            stress=_label(stress, (1, 3, 3)),
            has_stress=torch.tensor([stress is not None]),
        )

    def to_atoms(self) -> Atoms:
        """Numbers, positions, cell and pbc as ASE `Atoms`; no labels."""
        return Atoms(
            numbers=self.numbers.numpy(),
            positions=self.pos.detach().numpy(),
            cell=self.cell[0].detach().numpy(),
            pbc=self.pbc[0].numpy(),
        )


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
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    cell_array = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    periodic = np.asarray(pbc, dtype=bool).reshape(3)
    _check_periodic_vectors(cell_array, periodic)

    search_cell = _search_cell(pos, cell_array, periodic, cutoff)
    i, j, s = neighbour_list(
        "ijS", positions=pos, cell=search_cell, pbc=periodic, cutoff=cutoff
    )
    edge_index = torch.tensor(np.stack([i, j]).astype(np.int64)).reshape(2, -1)
    shifts = torch.tensor(np.asarray(s).astype(np.int64)).reshape(-1, 3)

    # Recompute with the expression every model uses, then filter: matscipy
    # keeps pairs at exactly the cutoff (theory post, construction step 4).
    lengths = _displacements(
        torch.tensor(pos),
        torch.tensor(cell_array).reshape(1, 3, 3),
        torch.zeros(edge_index.shape[1], dtype=torch.int64),
        edge_index,
        shifts,
    ).norm(dim=1)
    if bool((lengths < MIN_EDGE_LENGTH).any()):
        raise ValueError(
            f"atoms closer than {MIN_EDGE_LENGTH} Å (coincident atoms or images)"
        )
    keep = lengths < cutoff
    edge_index, shifts = edge_index[:, keep], shifts[keep]
    order = torch.argsort(edge_index[0], stable=True)
    return edge_index[:, order], shifts[order]


def edge_vectors(batch: Batch, pos: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Displacement vectors d_e = r_j - r_i + S_e C, shape (n_edges, 3).

    `pos` (n_atoms, 3) and `cell` (n_graphs, 3, 3) are passed explicitly so
    that callers can substitute differentiable or strained copies.
    """
    graph_of_edge = atom_graph(batch)[batch.edge_index[0]]
    return _displacements(pos, cell, graph_of_edge, batch.edge_index, batch.shifts)


def check_cutoff(batch: Batch, cutoff: float) -> None:
    """Raise ValueError if any graph in `batch` was built with a cutoff shorter
    than `cutoff`, the cutoff of the consumer calling this."""
    shortest = float(batch.cutoff.min())
    if shortest < cutoff:
        raise ValueError(
            f"graph built with cutoff {shortest} Å, shorter than the {cutoff} Å "
            "its consumer needs"
        )


def atom_graph(batch: Batch) -> torch.Tensor:
    """The graph index of every atom, shape (n_atoms,); zeros for a lone graph."""
    index = getattr(batch, "batch", None)
    if index is None:
        return torch.zeros(batch.pos.shape[0], dtype=torch.int64)
    return torch.as_tensor(index)


def _displacements(
    pos: torch.Tensor,
    cell: torch.Tensor,
    graph_of_edge: torch.Tensor,
    edge_index: torch.Tensor,
    shifts: torch.Tensor,
) -> torch.Tensor:
    # S_e C as an elementwise product summed over three terms, so that the
    # result for an edge does not depend on how many graphs are batched.
    shift_vectors = (shifts.to(pos.dtype).unsqueeze(-1) * cell[graph_of_edge]).sum(1)
    return pos[edge_index[1]] - pos[edge_index[0]] + shift_vectors


def _check_periodic_vectors(
    cell: npt.NDArray[np.float64], pbc: npt.NDArray[Any]
) -> None:
    periodic = cell[pbc]
    if len(periodic) == 0:
        return
    norms = np.linalg.norm(periodic, axis=1)
    if np.any(norms == 0):
        raise ValueError("a periodic direction has a zero cell vector")
    condition = np.linalg.cond(periodic / norms[:, None])
    if not condition <= MAX_CONDITION:
        raise ValueError(
            f"periodic cell vectors are nearly dependent (condition {condition:.1e})"
        )


def _search_cell(
    pos: npt.NDArray[np.float64],
    cell: npt.NDArray[np.float64],
    pbc: npt.NDArray[Any],
    cutoff: float,
) -> npt.NDArray[np.float64]:
    """The cell given to matscipy: periodic vectors as they are, non-periodic
    ones replaced by orthonormal directions (Gram-Schmidt) scaled to the
    extent of the atoms plus the cutoff. Non-periodic shifts are zero, so the
    replacements never enter a displacement."""
    search = cell.copy()
    basis = [v / np.linalg.norm(v) for v in cell[pbc]]
    basis = list(np.linalg.qr(np.array(basis).T)[0].T) if basis else []
    for direction in np.flatnonzero(~pbc):
        candidates = [e - sum((e @ b) * b for b in basis) for e in np.eye(3)]
        best = max(candidates, key=lambda v: float(np.linalg.norm(v)))
        unit = best / np.linalg.norm(best)
        basis.append(unit)
        extent = np.ptp(pos @ unit) if len(pos) else 0.0
        search[direction] = unit * max(extent + cutoff, MIN_SEARCH_LENGTH)
    if np.linalg.det(search) < 0 and not pbc.all():
        last = np.flatnonzero(~pbc)[-1]
        search[last] = -search[last]
    return search


def _current_results(atoms: Atoms) -> dict[str, Any]:
    """The calculator's stored results, if they describe `atoms` as they are
    now. Never triggers a calculation and never changes the calculator."""
    calc = atoms.calc
    if calc is None or getattr(calc, "atoms", None) is None:
        return {}
    if calc.check_state(atoms):
        return {}  # stale: the atoms changed since the results were stored
    return dict(calc.results)


def _label(value: npt.ArrayLike | None, shape: tuple[int, ...]) -> torch.Tensor:
    if value is None:
        return torch.zeros(shape, dtype=torch.float64)
    return torch.tensor(np.asarray(value, dtype=np.float64)).reshape(shape)
