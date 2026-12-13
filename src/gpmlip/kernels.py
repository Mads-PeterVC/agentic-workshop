"""Kernels over unit features and species.

See docs/theory/02_exact_gp_energies.qmd, section "Kernels".
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from gpmlip.featurizers import ValleOganov
from gpmlip.hyperparameters import Hyperparameter, HyperparameterLike
from gpmlip.units import Units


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
        raise NotImplementedError


class Sum(Kernel):
    left: Kernel
    right: Kernel

    def __init__(self, left: Kernel, right: Kernel) -> None:
        super().__init__()
        raise NotImplementedError


class Product(Kernel):
    left: Kernel
    right: Kernel

    def __init__(self, left: Kernel, right: Kernel) -> None:
        super().__init__()
        raise NotImplementedError


class Scale(Kernel):
    """a² k, with the signal scale a (eV) a hyperparameter, `scale`."""

    base: Kernel
    scale: Hyperparameter

    def __init__(self, base: Kernel, scale: HyperparameterLike = "auto") -> None:
        super().__init__()
        raise NotImplementedError


class SpeciesKernel(Kernel):
    """δ(z, z′) a_z a_z′ k(x, x′) (@eq-species), with one scale a_z per species
    in `species`, held as the vector hyperparameter `scale`."""

    base: Kernel
    species: tuple[int, ...]
    scale: Hyperparameter

    def __init__(
        self, base: Kernel, species: Sequence[int], scale: HyperparameterLike = "auto"
    ) -> None:
        super().__init__()
        raise NotImplementedError


class RBF(Kernel):
    """Squared exponential with one length scale per block (@eq-rbf), held as
    the vector hyperparameter `lengthscale`. `blocks=None` is one block over
    all features. `centre` is an optional centring vector."""

    lengthscale: Hyperparameter

    def __init__(
        self,
        blocks: Sequence[slice] | None = None,
        lengthscale: HyperparameterLike = "auto",
        centre: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        raise NotImplementedError


class NormalizedDot(Kernel):
    """(x·x′ / |x||x′|)^ζ (@eq-dot), ζ a fixed positive integer."""

    zeta: int

    def __init__(self, zeta: int = 2) -> None:
        super().__init__()
        raise NotImplementedError


def valle_oganov_blocks(featurizer: ValleOganov, global_: bool = False) -> list[slice]:
    """The radial and angular blocks of the atomic (or global) features,
    ordered by position."""
    raise NotImplementedError
