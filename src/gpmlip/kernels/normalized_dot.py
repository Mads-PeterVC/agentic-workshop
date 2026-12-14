"""Normalized dot-product kernel."""

from __future__ import annotations

import torch

from gpmlip.kernels.base import Kernel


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
