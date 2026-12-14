"""Kernel scaling and species-dependent covariance."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from gpmlip.hyperparameters import (
    Hyperparameter,
    HyperparameterLike,
    as_hyperparameter,
    residual_energy_scale,
)
from gpmlip.kernels.base import AUTO_RANGE, Kernel
from gpmlip.units import Units


def auto_signal_scale(units: Units, residuals: torch.Tensor) -> torch.Tensor:
    """a = std(r) / sqrt(mean_s Σ_{u∈s} w_u²)."""
    sum_w2 = torch.zeros(units.n_graphs, dtype=units.weight.dtype).index_add(
        0, units.graph, units.weight**2
    )
    return residual_energy_scale(residuals) / sum_w2.mean().sqrt()


def _resolve_scale(h: Hyperparameter, units: Units, residuals: torch.Tensor) -> None:
    a = auto_signal_scale(units, residuals.detach())
    h.resolve(a, (a / AUTO_RANGE, a * AUTO_RANGE))


class Scale(Kernel):
    """a² k, with the signal scale a (eV) a hyperparameter, `scale`."""

    base: Kernel
    scale: Hyperparameter

    def __init__(self, base: Kernel, scale: HyperparameterLike = "auto") -> None:
        super().__init__()
        self.base = base
        self.scale = as_hyperparameter(scale)

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        base: torch.Tensor = self.base(x1, z1, x2, z2)
        return self.scale.value**2 * base

    def resolve_auto(self, units: Units, residuals: torch.Tensor) -> None:
        self.base.resolve_auto(units, residuals)
        _resolve_scale(self.scale, units, residuals)


class SpeciesKernel(Kernel):
    """δ(z, z′) a_z a_z′ k(x, x′) (@eq-species), with one scale a_z per species
    in `species`, held as the vector hyperparameter `scale`."""

    base: Kernel
    species: tuple[int, ...]
    scale: Hyperparameter
    index: torch.Tensor

    def __init__(
        self, base: Kernel, species: Sequence[int], scale: HyperparameterLike = "auto"
    ) -> None:
        super().__init__()
        self.base = base
        self.species = tuple(int(z) for z in species)
        if len(set(self.species)) != len(self.species) or min(self.species) < 1:
            raise ValueError(f"species must be distinct atomic numbers: {species}")
        self.scale = as_hyperparameter(scale, shape=(len(self.species),))
        if tuple(self.scale.raw.shape) != (len(self.species),):
            raise ValueError(
                f"scale has shape {tuple(self.scale.raw.shape)}, expected "
                f"({len(self.species)},), one per species"
            )
        index = torch.full((max(self.species) + 1,), -1, dtype=torch.int64)
        index[torch.tensor(self.species)] = torch.arange(len(self.species))
        self.register_buffer("index", index)

    def _positions(self, z: torch.Tensor) -> torch.Tensor:
        """The position of each species in `species`; ValueError if absent."""
        known = (z >= 0) & (z < len(self.index))
        position = torch.full_like(z, -1)
        position[known] = self.index[z[known]]
        if bool((position < 0).any()):
            unknown = sorted(set(z[position < 0].tolist()))
            hint = " (species 0 marks global units)" if 0 in unknown else ""
            raise ValueError(
                f"species {unknown} not in the species kernel's {self.species}{hint}"
            )
        return position

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        a = self.scale.value
        a1 = a[self._positions(z1)]
        a2 = a[self._positions(z2)]
        same = (z1[:, None] == z2[None, :]).to(x1.dtype)
        base: torch.Tensor = self.base(x1, z1, x2, z2)
        return same * a1[:, None] * a2[None, :] * base

    def resolve_auto(self, units: Units, residuals: torch.Tensor) -> None:
        self._positions(units.species)
        self.base.resolve_auto(units, residuals)
        _resolve_scale(self.scale, units, residuals)
