"""Observation noise models, keyed by observation type.

See docs/theory/02_exact_gp_energies.qmd, section "Observations".
"""

from __future__ import annotations

import torch
from torch import nn

from gpmlip.hyperparameters import Hyperparameter, HyperparameterLike


class EnergyNoise(nn.Module):
    """Energy noise variance σ² ν(N), with σ (eV) the hyperparameter `sigma`."""

    sigma: Hyperparameter

    def __init__(self, sigma: HyperparameterLike = "auto") -> None:
        super().__init__()
        raise NotImplementedError

    def nu(self, n_atoms: torch.Tensor) -> torch.Tensor:
        """ν(N) for each structure."""
        raise NotImplementedError

    def variance(self, n_atoms: torch.Tensor) -> torch.Tensor:
        """σ² ν(N) for each structure, in eV²."""
        raise NotImplementedError

    def resolve_auto(self, residuals: torch.Tensor, n_atoms: torch.Tensor) -> None:
        """Derive "auto" value and bounds of σ from the residuals after the mean."""
        raise NotImplementedError


class PerAtom(EnergyNoise):
    """ν(N) = N."""


class PerStructure(EnergyNoise):
    """ν(N) = 1."""


class PerAtomSquared(EnergyNoise):
    """ν(N) = N²."""


class Noise(nn.Module):
    """Noise models by observation type; energy only in milestone 2."""

    energy: EnergyNoise

    def __init__(self, energy: EnergyNoise | None = None) -> None:
        super().__init__()
        raise NotImplementedError
