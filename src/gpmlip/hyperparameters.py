"""Positive hyperparameters with bounds, optimized in an unconstrained space.

See docs/theory/02_exact_gp_energies.qmd, section "Hyperparameters".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

Auto = Literal["auto"]
ValueLike = float | Sequence[float] | torch.Tensor

CARRY_MARGIN = 1e-3  # in log θ: how far inside new bounds a carried value is put
DTYPE = torch.float64


def _tensor(value: ValueLike) -> torch.Tensor:
    return torch.as_tensor(value, dtype=DTYPE).detach().clone()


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
    lower: torch.Tensor
    upper: torch.Tensor
    user_fixed: torch.Tensor
    auto_fixed: torch.Tensor
    held: torch.Tensor

    def __init__(
        self,
        value: ValueLike | Auto = "auto",
        bounds: tuple[ValueLike, ValueLike] | Auto = "auto",
        fixed: bool = False,
        shape: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self._auto_value = isinstance(value, str)
        self._auto_bounds = isinstance(bounds, str)
        if isinstance(value, str) and value != "auto":
            raise ValueError(f"value must be a number or 'auto', got {value!r}")
        if isinstance(bounds, str) and bounds != "auto":
            raise ValueError(f"bounds must be a pair or 'auto', got {bounds!r}")

        initial: torch.Tensor | None = None
        if not isinstance(value, str):
            initial = _tensor(value)
            if initial.dim() == 0 and shape != ():
                initial = initial.expand(shape).clone()
            shape = tuple(initial.shape)
            if not bool((initial > 0).all()):
                raise ValueError(f"a hyperparameter must be positive, got {initial}")

        self.raw = nn.Parameter(torch.zeros(shape, dtype=DTYPE))
        nan = torch.full(shape, math.nan, dtype=DTYPE)
        self.register_buffer("lower", nan.clone())
        self.register_buffer("upper", nan.clone())
        self.register_buffer("user_fixed", torch.full(shape, bool(fixed)))
        self.register_buffer("auto_fixed", torch.zeros(shape, dtype=torch.bool))
        # The exact value of fixed elements, which bypass the transform.
        self.register_buffer("held", nan.clone())
        # An explicit value waiting for its (auto) bounds.
        self._pending: torch.Tensor | None = initial

        if not isinstance(bounds, str):
            self._set_bounds(bounds)
            if initial is not None:
                self.set_value(initial)

    # --- State ----------------------------------------------------------------

    @property
    def auto_value(self) -> bool:
        """Whether the value is derived from data."""
        return self._auto_value

    @property
    def auto_bounds(self) -> bool:
        """Whether the bounds are derived from data."""
        return self._auto_bounds

    @property
    def resolved(self) -> bool:
        """Whether value and bounds are known."""
        # Both set_value and state_dict loading populate this buffer.
        return bool(torch.isfinite(self.held).all())

    @property
    def bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(lower, upper), each of the shape of θ."""
        return self.lower, self.upper

    @property
    def fixed(self) -> torch.Tensor:
        """Boolean mask of the shape of θ: the elements left out of optimization."""
        return self.user_fixed | self.auto_fixed

    # --- The transform ------------------------------------------------------------

    @property
    def value(self) -> torch.Tensor:
        """θ, differentiable with respect to `raw`. RuntimeError if unresolved."""
        if not self.resolved:
            raise RuntimeError(
                "hyperparameter not resolved: its value or bounds are 'auto' and "
                "no fit has derived them yet"
            )
        u = self.raw
        lo, hi = self.lower, self.upper
        delta = hi.log() - lo.log()
        # Each end from its own bound (@eq-transform): log θ = log lo + Δ s(u)
        # for u ≤ 0 and log hi − Δ s(−u) for u > 0, written with expm1 so that
        # θ stays distinct from the bound far into either tail.
        from_lower = lo + lo * torch.expm1(delta * torch.sigmoid(u))
        from_upper = hi + hi * torch.expm1(-delta * torch.sigmoid(-u))
        theta = torch.where(u <= 0, from_lower, from_upper)
        theta = torch.minimum(torch.maximum(theta, lo), hi)
        return torch.where(self.fixed, self.held, theta)

    def _raw_of(self, theta: torch.Tensor) -> torch.Tensor:
        """The inverse transform: u = log(a / b), a = log(θ/lo), b = log(hi/θ)."""
        lo, hi = self.lower, self.upper
        a = torch.log1p((theta - lo) / lo)
        b = torch.log1p((hi - theta) / theta)
        return a.log() - b.log()

    def set_value(self, value: ValueLike) -> None:
        """Set θ, by setting `raw`. ValueError outside the open interval."""
        theta = _tensor(value).expand(self.raw.shape).clone()
        if not self._bounds_known():
            raise RuntimeError("bounds not resolved yet")
        lo, hi = self.lower, self.upper
        if not bool(((theta > lo) & (theta < hi)).all()):
            raise ValueError(
                f"value {theta.tolist()} outside the open interval "
                f"({lo.tolist()}, {hi.tolist()})"
            )
        with torch.no_grad():
            self.raw.copy_(self._raw_of(theta))
            self.held.copy_(theta)

    def set_raw_from_unit(self, unit: torch.Tensor, mask: torch.Tensor) -> None:
        """Set the elements in `mask` to log θ = log lo + unit · Δ, unit ∈ (0, 1)."""
        unit = unit.clamp(1e-12, 1 - 1e-12)
        with torch.no_grad():
            raw = unit.log() - torch.log1p(-unit)
            self.raw.copy_(torch.where(mask, raw, self.raw))

    # --- Resolution ------------------------------------------------------------------

    def _bounds_known(self) -> bool:
        return not bool(self.lower.isnan().any())

    def _set_bounds(self, bounds: tuple[ValueLike, ValueLike]) -> None:
        lo = _tensor(bounds[0]).expand(self.raw.shape).clone()
        hi = _tensor(bounds[1]).expand(self.raw.shape).clone()
        if not bool(((lo > 0) & (lo < hi)).all()):
            raise ValueError(
                f"bounds must satisfy 0 < lower < upper, got {lo.tolist()}, "
                f"{hi.tolist()}"
            )
        self.lower.copy_(lo)
        self.upper.copy_(hi)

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
        shape = self.raw.shape
        derived = _tensor(value).expand(shape).clone()
        fix_mask = (
            torch.zeros(shape, dtype=torch.bool)
            if fix is None
            else torch.as_tensor(fix, dtype=torch.bool).expand(shape).clone()
        )
        # The value to place: a carried or explicit one, else the derived one.
        if self.resolved:
            current = self.value.detach().clone()
        elif self._pending is not None:
            current = self._pending
        else:
            current = derived
        newly_fixed = fix_mask & ~self.auto_fixed & self._auto_value & ~self.user_fixed
        current = torch.where(newly_fixed, derived, current)

        if self._auto_bounds:
            self._set_bounds(bounds)
        self.auto_fixed.copy_(fix_mask)

        lo, hi = self.lower.log(), self.upper.log()
        log_theta = current.log()
        margin = torch.minimum(torch.full_like(lo, CARRY_MARGIN), 0.5 * (hi - lo))
        inside = log_theta.clamp(lo + margin, hi - margin)
        # Automatic bounds can widen to retain a fixed value. With explicit
        # bounds, a newly derived fallback must fit inside the supplied interval.
        fixed = self.fixed
        outside_fixed = fixed & ((log_theta <= lo) | (log_theta >= hi))
        if self._auto_bounds and bool(outside_fixed.any()):
            self.lower.copy_(torch.where(outside_fixed, current / math.e, self.lower))
            self.upper.copy_(torch.where(outside_fixed, current * math.e, self.upper))
        elif not self._auto_bounds:
            current = torch.where(
                outside_fixed & self._auto_value, inside.exp(), current
            )
        moved = ~fixed & (inside != log_theta)
        self.set_value(torch.where(moved, inside.exp(), current))


HyperparameterLike = Hyperparameter | ValueLike | Auto


def residual_energy_scale(residuals: torch.Tensor) -> torch.Tensor:
    """Population standard deviation, with a 1 eV fallback for constant residuals."""
    residuals = residuals.detach()
    low, high = torch.aminmax(residuals)
    spread = residuals.std(correction=0)
    return torch.where(low == high, torch.ones_like(spread), spread)


def as_hyperparameter(
    value: HyperparameterLike, shape: tuple[int, ...] = ()
) -> Hyperparameter:
    """`value` itself if it is a Hyperparameter, else a new one with auto bounds."""
    if isinstance(value, Hyperparameter):
        return value
    return Hyperparameter(value, "auto", shape=shape)
