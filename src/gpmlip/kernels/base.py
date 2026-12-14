"""Kernel interface and algebra over kernels."""

from __future__ import annotations

import torch
from torch import nn

from gpmlip.units import Units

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
