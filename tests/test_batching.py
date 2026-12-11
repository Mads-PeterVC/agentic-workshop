"""Milestone 0, acceptance criteria 4 and 6: batching and precision.

docs/theory/00_formulation.qmd, "Invariants and checks".
"""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Batch

from gpmlip import StructureGraph, edge_vectors
from tests.structures import NEIGHBOUR_CASES, single_batch


@pytest.fixture
def graphs() -> list[StructureGraph]:
    return [StructureGraph.from_atoms(c.build(), c.cutoff) for c in NEIGHBOUR_CASES]


# Criterion 4: batching.


def test_batched_edge_vectors_equal_single_graph_ones(
    graphs: list[StructureGraph],
) -> None:
    batch = Batch.from_data_list(graphs)
    batched = edge_vectors(batch, batch.pos, batch.cell)
    one_by_one = [
        edge_vectors(b, b.pos, b.cell) for b in (single_batch(g) for g in graphs)
    ]
    # Exact on CPU: the arithmetic per edge is the same (tolerances, theory post).
    assert torch.equal(batched, torch.cat(one_by_one))


def test_batching_keeps_edge_order(graphs: list[StructureGraph]) -> None:
    batch = Batch.from_data_list(graphs)
    offsets = torch.cumsum(torch.tensor([0] + [g.num_nodes for g in graphs]), 0)
    expected = torch.cat(
        [g.edge_index + offset for g, offset in zip(graphs, offsets, strict=False)],
        dim=1,
    )
    assert torch.equal(batch.edge_index, expected)
    assert torch.equal(batch.shifts, torch.cat([g.shifts for g in graphs]))


def test_edges_stay_within_their_graph(graphs: list[StructureGraph]) -> None:
    batch = Batch.from_data_list(graphs)
    sender, receiver = batch.edge_index
    assert torch.equal(batch.batch[sender], batch.batch[receiver])


def test_graph_level_fields_stack(graphs: list[StructureGraph]) -> None:
    batch = Batch.from_data_list(graphs)
    n = len(graphs)
    assert batch.cell.shape == (n, 3, 3)
    assert batch.pbc.shape == (n, 3)
    assert batch.pbc.dtype == torch.bool
    assert batch.cutoff.shape == (n,)
    assert batch.energy.shape == (n,)
    assert batch.has_energy.shape == (n,)
    assert batch.stress.shape == (n, 3, 3)
    assert batch.has_stress.shape == (n,)
    assert batch.forces.shape == batch.pos.shape
    assert batch.force_mask.shape == (batch.num_nodes,)


# Criterion 6: precision.


def assert_precision(fields: dict[str, object]) -> None:
    for name, value in fields.items():
        if not isinstance(value, torch.Tensor):
            continue
        if value.is_floating_point():
            assert value.dtype == torch.float64, name
        elif value.dtype != torch.bool:
            assert value.dtype == torch.int64, name


def test_graph_precision(graphs: list[StructureGraph]) -> None:
    for graph in graphs:
        fields = graph.to_dict()
        assert fields["cutoff"].dtype == torch.float64
        assert_precision(fields)


def test_batch_precision(graphs: list[StructureGraph]) -> None:
    fields = Batch.from_data_list(graphs).to_dict()
    for name in ("batch", "ptr", "edge_index", "shifts", "numbers"):
        assert fields[name].dtype == torch.int64, name
    assert_precision(fields)
