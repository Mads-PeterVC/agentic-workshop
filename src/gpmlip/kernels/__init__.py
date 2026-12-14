"""Kernels over unit features and species.

See docs/theory/02_exact_gp_energies.qmd, section "Kernels".
"""

from gpmlip.featurizers import valle_oganov_blocks
from gpmlip.kernels.base import AUTO_RANGE, Kernel, Product, Sum
from gpmlip.kernels.normalized_dot import NormalizedDot
from gpmlip.kernels.rbf import AUTO_MAX_UNITS, AUTO_SEED, RBF
from gpmlip.kernels.wrappers import Scale, SpeciesKernel, auto_signal_scale

__all__ = [
    "AUTO_MAX_UNITS",
    "AUTO_RANGE",
    "AUTO_SEED",
    "RBF",
    "Kernel",
    "NormalizedDot",
    "Product",
    "Scale",
    "SpeciesKernel",
    "Sum",
    "auto_signal_scale",
    "valle_oganov_blocks",
]
