"""Structures and helpers for the milestone 1 acceptance tests.

Every reference value here is computed from ASE and the formulas of
docs/theory/01_valle_oganov.qmd, never from gpmlip's implementation.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import torch
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list
from torch_geometric.data import Batch

from gpmlip import StructureGraph, ValleOganov

# The defaults of the theory post's parameter table.
R_RADIAL = 6.0  # Å
BIN_WIDTH = 0.2  # Å
SIGMA_RADIAL = 0.2  # Å
R_ANGULAR = 4.0  # Å
N_ANGULAR_BINS = 30
SIGMA_ANGULAR = 0.2  # rad
GAMMA = 2.0
ETA = 20.0
ETA_ATOMIC = 1.0  # Å⁻³
N_SIGMA = 4.0

A, B = 29, 79  # two species; their identity does not matter

# Tolerances from the theory post.
FD_STEP = 1e-5  # Å for positions, dimensionless for strain
FD_RTOL = 1e-6  # times the largest feature value, divided by sigma_r
KINK_MARGIN = 1e-3  # Å
RTOL_IDENTITY = 1e-13
RTOL_INVARIANCE = 1e-12


def featurizer(
    species: tuple[int, ...] = (A, B), n_sigma: float = N_SIGMA
) -> ValleOganov:
    return ValleOganov(species, n_sigma=n_sigma)


def batch_of(atoms_list: list[Atoms], cutoff: float) -> Batch:
    graphs = [StructureGraph.from_atoms(atoms, cutoff) for atoms in atoms_list]
    return Batch.from_data_list(graphs)


def atomic(fz: ValleOganov, atoms: Atoms) -> torch.Tensor:
    batch = batch_of([atoms], fz.cutoff)
    return fz(batch, batch.pos, batch.cell).detach()


def global_(fz: ValleOganov, atoms: Atoms) -> torch.Tensor:
    batch = batch_of([atoms], fz.cutoff)
    return fz.global_features(batch, batch.pos, batch.cell).detach()[0]


def cutoff_function(r: float, r_cut: float = R_ANGULAR, gamma: float = GAMMA) -> float:
    """f_c of the theory post (@eq-cutoff)."""
    if r >= r_cut:
        return 0.0
    x = r / r_cut
    return float(1 + gamma * x ** (gamma + 1) - (gamma + 1) * x**gamma)


# --- Structures -------------------------------------------------------------


def rattled(atoms: Atoms, stdev: float, seed: int) -> Atoms:
    atoms = atoms.copy()
    atoms.rattle(stdev=stdev, seed=seed)
    atoms.wrap()
    return atoms


def cscl(seed: int) -> Atoms:
    """Two species on a CsCl lattice, 2×1×1, rattled by 0.01 Å.

    a = 3.07 Å keeps every distance at least 0.05 Å from a multiple of 0.2 Å,
    where the default radial kinks are.
    """
    atoms = Atoms(
        numbers=[A, B],
        positions=[[0.0, 0.0, 0.0], [1.535, 1.535, 1.535]],
        cell=[3.07, 3.07, 3.07],
        pbc=True,
    ).repeat((2, 1, 1))
    return rattled(atoms, 0.01, seed)


def triclinic_pair(seed: int) -> Atoms:
    """Four atoms of two species in a triclinic cell, at least 1.8 Å apart.

    The cell's own lattice distances stay at least 0.01 Å off the default
    radial kinks (multiples of 0.2 Å).
    """
    cell = np.array([[4.27, 0.0, 0.0], [1.31, 3.93, 0.0], [0.61, 1.13, 4.53]])
    rng = np.random.default_rng(seed)
    while True:
        atoms = Atoms(
            numbers=[A, A, B, B],
            positions=rng.random((4, 3)) @ cell,
            cell=cell,
            pbc=True,
        )
        if neighbor_list("d", atoms, 1.8).size == 0:
            return atoms


def cluster(seed: int, n_atoms: int = 5, box: float = 14.0) -> Atoms:
    """A small two-species cluster in a box, atoms at least 2 Å apart."""
    rng = np.random.default_rng(seed)
    numbers = [A if k % 2 == 0 else B for k in range(n_atoms)]
    while True:
        positions = rng.uniform(-2.5, 2.5, size=(n_atoms, 3))
        d = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
        if np.min(d[np.triu_indices(n_atoms, 1)]) >= 2.0:
            break
    return Atoms(
        numbers=numbers, positions=positions + box / 2, cell=[box] * 3, pbc=False
    )


def slab(seed: int) -> Atoms:
    """Two simple-cubic layers 3.07 Å apart, periodic in x and y, rattled 0.01 Å."""
    positions = [
        [3.07 * i, 3.07 * j, 3.07 * k + 8.0]
        for i in range(2)
        for j in range(2)
        for k in range(2)
    ]
    atoms = Atoms(
        numbers=[A] * 8,
        positions=positions,
        cell=[6.14, 6.14, 20.0],
        pbc=[True, True, False],
    )
    return rattled(atoms, 0.01, seed)


def fcc_cubic() -> Atoms:
    """Perfect cubic fcc at a = 3.61 Å: exactly collinear triplets, off kinks."""
    atoms: Atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    return atoms


def chain() -> Atoms:
    """A straight four-atom chain, spacing 1.93 Å, in a box."""
    positions = [[5.0 + 1.93 * k, 10.0, 10.0] for k in range(4)]
    return Atoms(
        numbers=[A] * 4, positions=positions, cell=[20.0, 20.0, 20.0], pbc=False
    )


# --- Geometry from ASE --------------------------------------------------------


def triplets(
    atoms: Atoms, r_cut: float = R_ANGULAR
) -> list[tuple[float, float, float]]:
    """(r, r', cos θ) for every unordered pair of distinct edges of every atom.

    cos θ is computed as d·d' / (r r') in numpy.
    """
    i, d_vec = neighbor_list("iD", atoms, r_cut)
    out = []
    for centre in range(len(atoms)):
        vectors = d_vec[i == centre]
        for p, q in itertools.combinations(range(len(vectors)), 2):
            u, v = vectors[p], vectors[q]
            ru, rv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
            out.append((ru, rv, float(np.dot(u, v) / (ru * rv))))
    return out


def _distance_to_kinks(x: float, period: float, offset: float) -> float:
    """Distance from x to the set {k·period ± offset : k integer}."""
    best = np.inf
    for sign in (1.0, -1.0):
        shifted = x - sign * offset
        best = min(best, abs(shifted - period * round(shifted / period)))
    return float(best)


def kink_margin(atoms: Atoms, n_sigma: float = N_SIGMA) -> float:
    """Smallest distance, in Å, of any pair or triplet from a non-smooth point.

    Radial kinks are at kΔ ± n_σσ_r, angular kinks at kΔ_θ ± n_σσ_θ; a
    triplet's angular distance is multiplied by its shorter edge. The angular
    cutoff r_a counts too: the features are only C¹ there.
    """
    radial_cut = R_RADIAL + n_sigma * SIGMA_RADIAL
    d = neighbor_list("d", atoms, radial_cut)
    margin = min(
        (_distance_to_kinks(float(r), BIN_WIDTH, n_sigma * SIGMA_RADIAL) for r in d),
        default=np.inf,
    )
    margin = min(margin, float(np.min(np.abs(d - R_ANGULAR), initial=np.inf)))
    width = np.pi / N_ANGULAR_BINS
    for r, r2, cos in triplets(atoms):
        theta = float(np.arccos(np.clip(cos, -1.0, 1.0)))
        margin = min(
            margin,
            min(r, r2) * _distance_to_kinks(theta, width, n_sigma * SIGMA_ANGULAR),
        )
    return float(margin)


def kink_free(build: Callable[[int], Atoms], seeds: range = range(1000)) -> Atoms:
    """The first structure built from `seeds` whose kink margin is large enough."""
    for seed in seeds:
        atoms = build(seed)
        if kink_margin(atoms) >= KINK_MARGIN:
            return atoms
    raise RuntimeError("no kink-free structure found")


# --- Jacobians ------------------------------------------------------------------

FeatureFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def feature_fn(
    fz: ValleOganov, atoms: Atoms, global_features: bool
) -> tuple[FeatureFn, Batch]:
    """f(pos, cell) for one structure, atomic or global features."""
    batch = batch_of([atoms], fz.cutoff)

    def f(pos: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        if global_features:
            return fz.global_features(batch, pos, cell)
        return fz(batch, pos, cell)

    return f, batch


def strained(
    pos: torch.Tensor, cell: torch.Tensor, strain: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and cell under the deformation I + (ε + εᵀ)/2 (milestone 0)."""
    deformation = torch.eye(3, dtype=pos.dtype) + 0.5 * (strain + strain.T)
    return pos @ deformation, cell @ deformation


def jacobians(
    fz: ValleOganov, atoms: Atoms, global_features: bool
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Autograd and central finite-difference Jacobians, w.r.t. positions and strain."""
    f, batch = feature_fn(fz, atoms, global_features)
    pos0 = batch.pos.detach().clone()
    cell0 = batch.cell.detach().clone()
    zero = torch.zeros(3, 3, dtype=torch.float64)

    def of_pos(pos: torch.Tensor) -> torch.Tensor:
        return f(pos, cell0)

    def of_strain(strain: torch.Tensor) -> torch.Tensor:
        pos, cell = strained(pos0, cell0[0], strain)
        return f(pos, cell.unsqueeze(0))

    out = {}
    for name, fn, x0 in (("positions", of_pos, pos0), ("strain", of_strain, zero)):
        auto = torch.autograd.functional.jacobian(fn, x0)
        columns = []
        for k in range(x0.numel()):
            step = torch.zeros(x0.numel(), dtype=x0.dtype)
            step[k] = FD_STEP
            step = step.reshape(x0.shape)
            columns.append((fn(x0 + step) - fn(x0 - step)).detach() / (2 * FD_STEP))
        fd = torch.stack(columns, dim=-1).reshape(auto.shape)
        out[name] = (auto, fd)
    return out


def fd_tolerance(values: torch.Tensor) -> float:
    return float(FD_RTOL * values.abs().max() / SIGMA_RADIAL)


def max_abs(x: npt.ArrayLike | torch.Tensor) -> float:
    return float(np.max(np.abs(np.asarray(x)))) if np.size(np.asarray(x)) else 0.0
