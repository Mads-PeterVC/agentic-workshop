"""Aggregation of latent unit covariances into structure covariances."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_geometric.data import Batch

from gpmlip._observations import Observations
from gpmlip.kernels.base import Kernel
from gpmlip.means import Mean
from gpmlip.units import Units

if TYPE_CHECKING:
    from gpmlip.model import GPModel

# Within-structure blocks of a test batch are formed in groups of structures
# with at most this many units, so that memory stays bounded.
DIAGONAL_CHUNK_UNITS = 2048


def segment_rows(matrix: torch.Tensor, units: Units) -> torch.Tensor:
    """W M: rows of `matrix` (U, k), weighted and summed per graph, (n_graphs, k)."""
    out = torch.zeros(units.n_graphs, matrix.shape[1], dtype=matrix.dtype)
    return out.index_add(0, units.graph, units.weight[:, None] * matrix)


def weighted_cross(kernel: Kernel, units1: Units, units2: Units) -> torch.Tensor:
    """W1 K(U1, U2) W2ᵀ, (n1, n2)."""
    k = kernel(units1.features, units1.species, units2.features, units2.species)
    return segment_rows(segment_rows(k, units1).T, units2).T


def _graph_offsets(units: Units) -> list[int]:
    counts = torch.bincount(units.graph, minlength=units.n_graphs)
    return [0, *torch.cumsum(counts, 0).tolist()]


def weighted_cross_diagonal(
    kernel: Kernel, units1: Units, units2: Units
) -> torch.Tensor:
    """diag(W1 K(U1, U2) W2ᵀ), (n_graphs,), from within-structure blocks only.

    The two unit sets belong to the same structures (the same batch at two
    geometries)."""
    offsets1, offsets2 = _graph_offsets(units1), _graph_offsets(units2)
    n = units1.n_graphs
    parts = []
    start = 0
    while start < n:
        stop = start + 1
        while (
            stop < n
            and offsets1[stop + 1] - offsets1[start] <= DIAGONAL_CHUNK_UNITS
            and offsets2[stop + 1] - offsets2[start] <= DIAGONAL_CHUNK_UNITS
        ):
            stop += 1
        a, b = offsets1[start], offsets1[stop]
        c, d = offsets2[start], offsets2[stop]
        g1, g2 = units1.graph[a:b], units2.graph[c:d]
        k = kernel(
            units1.features[a:b],
            units1.species[a:b],
            units2.features[c:d],
            units2.species[c:d],
        )
        same = (g1[:, None] == g2[None, :]).to(k.dtype)
        weighted = units1.weight[a:b, None] * k * same * units2.weight[None, c:d]
        part = torch.zeros(stop - start, dtype=k.dtype).index_add(
            0, g1 - start, weighted.sum(1)
        )
        parts.append(part)
        start = stop
    return torch.cat(parts)


def mean_covariance(
    mean: Mean, batch1: Batch, batch2: Batch, diagonal: bool = False
) -> torch.Tensor | None:
    """Φ1 B Φ2ᵀ of the mean's own covariance, or its diagonal; None without one."""
    basis1 = mean.basis(batch1)
    if basis1 is None:
        return None
    basis2 = basis1 if batch2 is batch1 else mean.basis(batch2)
    assert basis2 is not None
    left = basis1 @ mean.basis_covariance()
    return (left * basis2).sum(1) if diagonal else left @ basis2.T


def prior_cross_covariance(
    kernel: Kernel,
    mean: Mean,
    units1: Units,
    units2: Units,
    batch1: Batch,
    batch2: Batch,
    *,
    diagonal: bool = False,
) -> torch.Tensor:
    """Latent energy covariance, or paired diagonal for one batch at two geometries."""
    if diagonal:
        if batch1 is not batch2:
            raise ValueError("the paired covariance diagonal requires the same batch")
        out = weighted_cross_diagonal(kernel, units1, units2)
    else:
        out = weighted_cross(kernel, units1, units2)
    extra = mean_covariance(mean, batch1, batch2, diagonal)
    return out if extra is None else out + extra


def observation_cross_covariance(
    model: GPModel, left: Observations, right: Observations
) -> torch.Tensor:
    """Latent covariance between independently selected observation rows."""
    batch1, batch2 = left.batch, right.batch

    def right_rows(pos1: torch.Tensor) -> torch.Tensor:
        units1 = model.units(model.featurizer, batch1, pos1, batch1.cell)

        def cross(pos2: torch.Tensor) -> torch.Tensor:
            units2 = model.units(model.featurizer, batch2, pos2, batch2.cell)
            return prior_cross_covariance(
                model.kernel, model.mean, units1, units2, batch1, batch2
            ).T

        return right.apply(cross).T

    return left.apply(right_rows)
