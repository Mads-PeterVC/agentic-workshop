"""Prior means of the energy.

See docs/theory/02_exact_gp_energies.qmd, section "Means".
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch_geometric.data import Batch

from gpmlip.graph import atom_graph

PINV_RTOL = 1e-10  # singular values below this times the largest are dropped
SPAN_TOLERANCE = 1e-8  # composition outside the training span, relative


class Mean(nn.Module):
    """A prior mean of the energy, m_s; an EnergyFunction.

    `fit` is called once per fit, with the labelled training structures, before
    hyperparameter optimization. `basis` and `basis_covariance` give the mean's
    own prior covariance Φ B Φᵀ, or None for a mean without one. The mean's
    Hyperparameters are optimized with the rest of the model's.
    """

    def fit(self, batch: Batch) -> None:
        return None

    def forward(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """m_s, shape (n_graphs,)."""
        raise NotImplementedError

    def basis(self, batch: Batch) -> torch.Tensor | None:
        """Φ, shape (n_graphs, p), independent of positions; None by default."""
        return None

    def forces(self, batch: Batch) -> torch.Tensor:
        """Prior mean of the forces, with parameter gradients during fitting."""
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            pos = batch.pos.detach().clone().requires_grad_(True)
            energy: torch.Tensor = self(batch, pos, batch.cell.detach())
            if energy.requires_grad:
                gradients: tuple[torch.Tensor | None, ...] = torch.autograd.grad(
                    energy.sum(), pos, allow_unused=True, create_graph=create_graph
                )
                (gradient,) = gradients
                if gradient is not None:
                    return -gradient
        return torch.zeros_like(pos)

    def basis_covariance(self) -> torch.Tensor:
        """B, shape (p, p)."""
        raise NotImplementedError


class ZeroMean(Mean):
    """m_s = 0."""

    def forward(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        return torch.zeros(int(cell.shape[0]), dtype=pos.dtype)


def compositions(batch: Batch, species: Sequence[int]) -> torch.Tensor:
    """(n_graphs, S): the number of atoms of each species in each structure.
    ValueError for an atomic number not in `species`."""
    numbers = torch.as_tensor(batch.numbers, dtype=torch.int64)
    table = torch.full((max(max(species), int(numbers.max())) + 1,), -1)
    table[torch.tensor(list(species))] = torch.arange(len(species))
    column = table[numbers]
    if bool((column < 0).any()):
        unknown = sorted(set(numbers[column < 0].tolist()))
        raise ValueError(f"atomic numbers {unknown} not in the species {species}")
    n_graphs = int(batch.cell.shape[0])
    out = torch.zeros(n_graphs, len(species), dtype=torch.float64)
    out.index_put_(
        (atom_graph(batch), column),
        torch.ones(len(numbers), dtype=torch.float64),
        accumulate=True,
    )
    return out


class CompositionMean(Mean):
    """m_s = n_sᵀβ, β the minimum-norm least-squares fit to the training
    energies (`coefficients`, one per species), fixed after `fit`.

    Raises ValueError for a composition outside the row space of the training
    compositions, including a species absent from the training data.
    """

    coefficients: torch.Tensor
    row_space: torch.Tensor

    def __init__(self, species: Sequence[int]) -> None:
        super().__init__()
        self.species = tuple(sorted(int(z) for z in species))
        if not self.species:
            raise ValueError("at least one species is needed")
        s = len(self.species)
        self.register_buffer("coefficients", torch.zeros(s, dtype=torch.float64))
        # An orthonormal basis of the training compositions' row space, (S, r).
        self.register_buffer("row_space", torch.zeros(s, 0, dtype=torch.float64))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # The number of observed composition directions is only known after fit.
        basis = state_dict.get(prefix + "row_space")
        species_count = len(self.species)
        if (
            isinstance(basis, torch.Tensor)
            and basis.ndim == 2
            and basis.shape[0] == species_count
            and basis.shape[1] <= species_count
        ):
            self.row_space = self.row_space.new_empty(basis.shape)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def fit(self, batch: Batch) -> None:
        n = compositions(batch, self.species)
        y = torch.as_tensor(batch.energy, dtype=torch.float64).reshape(-1)
        _, singular, vh = torch.linalg.svd(n, full_matrices=False)
        rank = int((singular > PINV_RTOL * singular[0]).sum())
        self.coefficients = torch.linalg.pinv(n, rtol=PINV_RTOL) @ y
        self.row_space = vh[:rank].T.contiguous()

    def forces(self, batch: Batch) -> torch.Tensor:
        # A composition offset is constant in the atomic coordinates, including
        # compositions represented only by force labels.
        return torch.zeros_like(batch.pos)

    def forward(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        if self.row_space.shape[1] == 0:
            raise RuntimeError("CompositionMean is not fitted")
        n = compositions(batch, self.species)
        outside = n - (n @ self.row_space) @ self.row_space.T
        bad = outside.norm(dim=1) > SPAN_TOLERANCE * n.norm(dim=1)
        if bool(bad.any()):
            structure = int(bad.nonzero()[0])
            raise ValueError(
                f"structure {structure} has composition "
                f"{dict(zip(self.species, n[structure].tolist(), strict=True))}, "
                "outside the span of the training compositions: the composition "
                "mean is not determined there (a species absent from the "
                "training data, or a ratio the training data do not vary)"
            )
        return (n @ self.coefficients).to(pos.dtype)
