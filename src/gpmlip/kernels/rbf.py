"""Squared exponential kernel over blocks of features."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch

from gpmlip.hyperparameters import Hyperparameter, HyperparameterLike, as_hyperparameter
from gpmlip.kernels.base import AUTO_RANGE, Kernel
from gpmlip.units import Units

AUTO_MAX_UNITS = 1000  # units drawn for the median distance of the auto rule
AUTO_SEED = 0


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
