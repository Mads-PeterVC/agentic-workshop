"""Positive hyperparameters with bounds, optimized in an unconstrained space.

See docs/theory/02_exact_gp_energies.qmd, section "Hyperparameters".
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

Auto = Literal["auto"]
ValueLike = float | Sequence[float] | torch.Tensor


class Hyperparameter(nn.Module):
    """A positive value θ, scalar or vector, with bounds 0 < lower < upper.

    θ is a smooth, strictly increasing function of an unconstrained raw
    parameter `raw` (@eq-transform). `value` and `bounds` may be "auto": they
    are then derived from the training data by the object that owns the
    hyperparameter, at the first fit (the value) or at every fit (the bounds).
    `shape` is the shape of θ; it is taken from `value` when that is explicit.
    An explicit value outside the open interval of explicit bounds raises
    ValueError. A fixed hyperparameter is not optimized.
    """

    raw: nn.Parameter

    def __init__(
        self,
        value: ValueLike | Auto = "auto",
        bounds: tuple[ValueLike, ValueLike] | Auto = "auto",
        fixed: bool = False,
        shape: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        raise NotImplementedError

    @property
    def value(self) -> torch.Tensor:
        """θ, differentiable with respect to `raw`. RuntimeError if unresolved."""
        raise NotImplementedError

    def set_value(self, value: ValueLike) -> None:
        """Set θ, by setting `raw`. ValueError outside the open interval."""
        raise NotImplementedError

    @property
    def bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(lower, upper), each of the shape of θ."""
        raise NotImplementedError

    @property
    def fixed(self) -> torch.Tensor:
        """Boolean mask of the shape of θ: the elements left out of optimization."""
        raise NotImplementedError

    @property
    def auto_value(self) -> bool:
        """Whether the value is derived from data."""
        raise NotImplementedError

    @property
    def auto_bounds(self) -> bool:
        """Whether the bounds are derived from data."""
        raise NotImplementedError

    @property
    def resolved(self) -> bool:
        """Whether value and bounds are known."""
        raise NotImplementedError

    def resolve(
        self,
        value: ValueLike,
        bounds: tuple[ValueLike, ValueLike],
        fix: torch.Tensor | None = None,
    ) -> None:
        """Supply the data-derived value and bounds.

        Only the parts that are "auto" are taken: the value at the first
        resolution, the bounds every time. A value carried over from an
        earlier fit is moved to at least 1e-3 inside the new bounds in log θ.
        `fix` marks elements to fix (a block with no non-zero distance).
        """
        raise NotImplementedError


HyperparameterLike = Hyperparameter | ValueLike | Auto


def as_hyperparameter(
    value: HyperparameterLike, shape: tuple[int, ...] = ()
) -> Hyperparameter:
    """`value` itself if it is a Hyperparameter, else a new one with auto bounds."""
    raise NotImplementedError
