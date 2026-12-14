"""Kernels over unit features and species.

See docs/theory/02_exact_gp_energies.qmd, section "Kernels".
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch
from torch import nn

from gpmlip.featurizers import ValleOganov
from gpmlip.hyperparameters import (
    Hyperparameter,
    HyperparameterLike,
    as_hyperparameter,
    residual_energy_scale,
)
from gpmlip.units import Units

AUTO_MAX_UNITS = 1000  # units drawn for the median distance of the auto rule
AUTO_SEED = 0
AUTO_RANGE = 100.0  # auto bounds are [θ / AUTO_RANGE, θ · AUTO_RANGE]


class Kernel(nn.Module):
    """A positive semidefinite kernel, twice differentiable in x1 and x2.

    Subclasses implement `forward(x1, z1, x2, z2) -> (n1, n2)`; kernels that
    ignore species ignore z. `k1 + k2` and `k1 * k2` build Sum and Product.
    """

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError

    def __add__(self, other: Kernel) -> Sum:
        return Sum(self, other)

    def __mul__(self, other: Kernel) -> Product:
        return Product(self, other)

    def resolve_auto(self, units: Units, residuals: torch.Tensor) -> None:
        """Derive "auto" values and bounds from the training units and the
        residuals after the mean. The default resolves the child kernels."""
        for child in self.children():
            if isinstance(child, Kernel):
                child.resolve_auto(units, residuals)


class Sum(Kernel):
    left: Kernel
    right: Kernel

    def __init__(self, left: Kernel, right: Kernel) -> None:
        super().__init__()
        self.left = left
        self.right = right

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        left: torch.Tensor = self.left(x1, z1, x2, z2)
        right: torch.Tensor = self.right(x1, z1, x2, z2)
        return left + right


class Product(Kernel):
    left: Kernel
    right: Kernel

    def __init__(self, left: Kernel, right: Kernel) -> None:
        super().__init__()
        self.left = left
        self.right = right

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        left: torch.Tensor = self.left(x1, z1, x2, z2)
        right: torch.Tensor = self.right(x1, z1, x2, z2)
        return left * right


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


def _median(values: torch.Tensor) -> float:
    """The median, the mean of the two middle values for an even count."""
    ordered = values.sort().values
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return float(0.5 * (ordered[middle - 1] + ordered[middle]))


class RBF(Kernel):
    """Squared exponential with one length scale per block (@eq-rbf), held as
    the vector hyperparameter `lengthscale`. `blocks=None` is one block over
    all features. `centre` is an optional centring vector."""

    lengthscale: Hyperparameter
    centre: torch.Tensor | None

    def __init__(
        self,
        blocks: Sequence[slice] | None = None,
        lengthscale: HyperparameterLike = "auto",
        centre: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.blocks = None if blocks is None else list(blocks)
        n_blocks = 1 if self.blocks is None else len(self.blocks)
        self.lengthscale = as_hyperparameter(lengthscale, shape=(n_blocks,))
        if self.lengthscale.raw.numel() not in (1, n_blocks):
            raise ValueError(
                f"{self.lengthscale.raw.numel()} length scales for {n_blocks} blocks"
            )
        if centre is None:
            self.centre = None
        else:
            self.register_buffer(
                "centre", torch.as_tensor(centre, dtype=torch.float64).clone()
            )

    def _blocks(self, dim: int) -> list[slice]:
        """The blocks, checked to partition [0, dim)."""
        if self.blocks is None:
            return [slice(0, dim)]
        position = 0
        for block in sorted(self.blocks, key=lambda s: s.start or 0):
            if block.step not in (None, 1) or block.stop is None:
                raise ValueError(f"block {block} is not a contiguous slice")
            start = block.start or 0
            if start != position or block.stop <= start:
                raise ValueError(
                    f"the blocks do not partition [0, {dim}): {block} should "
                    f"start at {position}"
                )
            position = block.stop
        if position != dim:
            raise ValueError(
                f"the blocks do not partition [0, {dim}): they end at {position}"
            )
        return self.blocks

    def _per_dimension(self, dim: int) -> torch.Tensor:
        """The length scale of each feature dimension, shape (dim,)."""
        blocks = self._blocks(dim)
        ell = self.lengthscale.value.reshape(-1).expand(len(blocks))
        block_of_dim = torch.empty(dim, dtype=torch.int64)
        for b, block in enumerate(blocks):
            block_of_dim[block] = b
        return ell[block_of_dim]

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        ell = self._per_dimension(x1.shape[1])
        if self.centre is not None:
            x1 = x1 - self.centre
            x2 = x2 - self.centre
        s1 = x1 / ell
        s2 = x2 / ell
        # Expanded, and not clamped at zero: a clamp passes no gradient where
        # it is active and would lose the mixed second derivative k/ℓ².
        squared = (
            (s1 * s1).sum(1)[:, None] + (s2 * s2).sum(1)[None, :] - 2 * (s1 @ s2.T)
        )
        return torch.exp(-0.5 * squared)

    def resolve_auto(self, units: Units, residuals: torch.Tensor) -> None:
        x = units.features.detach()
        if len(x) > AUTO_MAX_UNITS:
            generator = torch.Generator().manual_seed(AUTO_SEED)
            x = x[torch.randperm(len(x), generator=generator)[:AUTO_MAX_UNITS]]
        blocks = self._blocks(x.shape[1])
        if self.lengthscale.raw.numel() == 1:
            blocks = [slice(0, x.shape[1])]
        values, fix = [], []
        for block in blocks:
            distances = torch.pdist(x[:, block])
            distances = distances[distances > 0]
            fix.append(len(distances) == 0)
            values.append(1.0 if fix[-1] else _median(distances))
        if any(fix):
            empty = [b for b, f in zip(blocks, fix, strict=True) if f]
            warnings.warn(
                f"feature blocks {empty} have no non-zero distance in the "
                "training data; their length scale will be held fixed",
                UserWarning,
                stacklevel=2,
            )
        shape = self.lengthscale.raw.shape
        value = torch.tensor(values, dtype=torch.float64).reshape(shape)
        self.lengthscale.resolve(
            value,
            (value / AUTO_RANGE, value * AUTO_RANGE),
            fix=torch.tensor(fix).reshape(shape),
        )


class NormalizedDot(Kernel):
    """(x·x′ / |x||x′|)^ζ (@eq-dot), ζ a fixed positive integer."""

    zeta: int

    def __init__(self, zeta: int = 2) -> None:
        super().__init__()
        if isinstance(zeta, bool) or not isinstance(zeta, int) or zeta < 1:
            raise ValueError(f"zeta must be a positive integer, got {zeta!r}")
        self.zeta = zeta

    def forward(
        self, x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        n1 = x1.norm(dim=1)
        n2 = x2.norm(dim=1)
        if bool((n1 == 0).any()) or bool((n2 == 0).any()):
            raise ValueError(
                "NormalizedDot is undefined for a unit with zero features; use RBF"
            )
        cosine = (x1 @ x2.T) / (n1[:, None] * n2[None, :])
        out: torch.Tensor = cosine**self.zeta
        return out


def valle_oganov_blocks(featurizer: ValleOganov, global_: bool = False) -> list[slice]:
    """The radial and angular blocks of the atomic (or global) features,
    ordered by position."""
    if global_:
        slices = [
            *featurizer.global_radial_slices.values(),
            *featurizer.global_angular_slices.values(),
        ]
    else:
        slices = [
            *featurizer.radial_slices.values(),
            *featurizer.angular_slices.values(),
        ]
    return sorted(slices, key=lambda s: int(s.start))
