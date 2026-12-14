"""Observation noise models, keyed by observation type.

See docs/theory/02_exact_gp_energies.qmd, section "Observations".
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from gpmlip.hyperparameters import (
    Hyperparameter,
    HyperparameterLike,
    as_hyperparameter,
    residual_energy_scale,
)

AUTO_FRACTION = 1e-2  # auto σ: this fraction of the residuals' spread
AUTO_LOWER = 1e-3  # auto bounds: [AUTO_LOWER σ, AUTO_UPPER σ]
AUTO_UPPER = 1e2


class EnergyNoise(nn.Module):
    """Energy noise variance σ² ν(N), with σ (eV) the hyperparameter `sigma`."""

    sigma: Hyperparameter

    def __init__(self, sigma: HyperparameterLike = "auto") -> None:
        super().__init__()
        self.sigma = as_hyperparameter(sigma)

    def nu(self, n_atoms: torch.Tensor) -> torch.Tensor:
        """ν(N) for each structure."""
        raise NotImplementedError

    def variance(self, n_atoms: torch.Tensor) -> torch.Tensor:
        """σ² ν(N) for each structure, in eV²."""
        return self.sigma.value**2 * self.nu(n_atoms)

    def resolve_auto(self, residuals: torch.Tensor, n_atoms: torch.Tensor) -> None:
        """Derive "auto" value and bounds of σ from the residuals after the mean."""
        nu = self.nu(n_atoms.to(torch.float64))
        sigma = AUTO_FRACTION * residual_energy_scale(residuals) / nu.mean().sqrt()
        self.sigma.resolve(sigma, (AUTO_LOWER * sigma, AUTO_UPPER * sigma))


class PerAtom(EnergyNoise):
    """ν(N) = N."""

    def nu(self, n_atoms: torch.Tensor) -> torch.Tensor:
        return n_atoms.to(torch.float64)


class PerStructure(EnergyNoise):
    """ν(N) = 1."""

    def nu(self, n_atoms: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(n_atoms, dtype=torch.float64)


class PerAtomSquared(EnergyNoise):
    """ν(N) = N²."""

    def nu(self, n_atoms: torch.Tensor) -> torch.Tensor:
        return n_atoms.to(torch.float64) ** 2


class ForceNoise(nn.Module):
    """Independent noise for each observed Cartesian component."""

    sigma: Hyperparameter

    def __init__(self, sigma: HyperparameterLike = "auto") -> None:
        super().__init__()
        self.sigma = as_hyperparameter(sigma)

    def variance(self) -> torch.Tensor:
        return self.sigma.value.square()

    def resolve_auto(self, residuals: torch.Tensor) -> None:
        # The unit fallback in residual_energy_scale is 1 eV/Å here.
        sigma = AUTO_FRACTION * residual_energy_scale(residuals)
        self.sigma.resolve(sigma, (AUTO_LOWER * sigma, AUTO_UPPER * sigma))


class Noise(nn.Module):
    """Noise models by observation type."""

    energy: EnergyNoise
    force: ForceNoise | None

    def __init__(
        self, energy: EnergyNoise | None = None, *, force: ForceNoise | None = None
    ) -> None:
        super().__init__()
        self.energy = PerAtom() if energy is None else energy
        self.force = force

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
        if self.force is None and prefix + "force.sigma.raw" in state_dict:
            self.force = ForceNoise()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
