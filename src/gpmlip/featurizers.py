"""Featurizers: from a batch of graphs to features per atom.

See docs/theory/01_valle_oganov.qmd.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch
from torch_geometric.data import Batch

from gpmlip.graph import atom_graph, check_cutoff, edge_vectors

# r_radial / bin_width must be an integer to within this, relative.
BIN_RATIO_TOLERANCE = 1e-9
# cos θ is clamped to [-1 + COS_CLAMP, 1 - COS_CLAMP], so that collinear
# triplets have a finite derivative (theory post, "Collinear triplets").
COS_CLAMP = 4 * torch.finfo(torch.float64).eps
# A cell is singular when |det C| is below this times the product of the
# lengths of its vectors, as in gpmlip.derivatives.
SINGULAR_VOLUME = 1e-10


@runtime_checkable
class Featurizer(Protocol):
    """Atomic features computed from edge vectors, differentiable by autograd."""

    @property
    def species(self) -> tuple[int, ...]:
        """Sorted atomic numbers the featurizer accepts."""
        ...

    @property
    def cutoff(self) -> float:
        """Longest edge the featurizer needs, in Å."""
        ...

    @property
    def dim(self) -> int:
        """Length of the atomic feature vectors."""
        ...

    def __call__(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Atomic features, shape (n_atoms, dim)."""
        ...


@runtime_checkable
class GlobalFeaturizer(Featurizer, Protocol):
    """A featurizer that also has one feature vector per structure."""

    @property
    def dim_global(self) -> int:
        """Length of the global feature vectors."""
        ...

    @property
    def global_fixed_size(self) -> bool:
        """Whether global features are comparable only across structures with
        the same number of atoms and, for structures not periodic in all three
        directions, the same cell volume."""
        ...

    def global_features(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Global features, shape (n_graphs, dim_global)."""
        ...


class ValleOganov:
    """Valle–Oganov fingerprint, atomic and global (agox's `Fingerprint`).

    Distances in Å, angles in radians. `eta_atomic` is in Å⁻³. See
    docs/theory/01_valle_oganov.qmd for the definitions and the parameters.
    """

    def __init__(
        self,
        species: Sequence[int],
        r_radial: float = 6.0,
        bin_width: float = 0.2,
        sigma_radial: float = 0.2,
        r_angular: float = 4.0,
        n_angular_bins: int = 30,
        sigma_angular: float = 0.2,
        gamma: float = 2.0,
        eta: float = 20.0,
        eta_atomic: float = 1.0,
        n_sigma: float = 4.0,
    ) -> None:
        positive = {
            "r_radial": r_radial,
            "bin_width": bin_width,
            "sigma_radial": sigma_radial,
            "r_angular": r_angular,
            "n_angular_bins": n_angular_bins,
            "sigma_angular": sigma_angular,
            "n_sigma": n_sigma,
        }
        for name, value in positive.items():
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if len(species) == 0:
            raise ValueError("at least one species is needed")
        ratio = r_radial / bin_width
        n_radial = round(ratio)
        if n_radial < 1 or abs(ratio - n_radial) > BIN_RATIO_TOLERANCE * ratio:
            raise ValueError(
                f"r_radial / bin_width = {ratio} must be an integer, so that the "
                "last radial bin ends at r_radial"
            )
        if n_sigma * sigma_angular > math.pi:
            raise ValueError(
                f"n_sigma * sigma_angular = {n_sigma * sigma_angular} exceeds π: "
                "the reflection at 0 and π would lose mass"
            )
        if gamma < 1:
            raise ValueError(f"gamma must be at least 1, got {gamma}")

        self._species = tuple(sorted({int(z) for z in species}))
        self.r_radial = float(r_radial)
        self.bin_width = float(bin_width)
        self.sigma_radial = float(sigma_radial)
        self.r_angular = float(r_angular)
        self.n_angular_bins = int(n_angular_bins)
        self.sigma_angular = float(sigma_angular)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.eta_atomic = float(eta_atomic)
        self.n_sigma = float(n_sigma)
        self._n_radial = n_radial

        s = len(self._species)
        n_r, n_a = self._n_radial, self.n_angular_bins
        self._pairs = list(itertools.combinations_with_replacement(self._species, 2))
        p = len(self._pairs)
        self._radial_slices = {
            z: slice(k * n_r, (k + 1) * n_r) for k, z in enumerate(self._species)
        }
        self._angular_slices = {
            pair: slice(s * n_r + k * n_a, s * n_r + (k + 1) * n_a)
            for k, pair in enumerate(self._pairs)
        }
        self._global_radial_slices = {
            pair: slice(k * n_r, (k + 1) * n_r) for k, pair in enumerate(self._pairs)
        }
        triplets = [(c, *pair) for c in self._species for pair in self._pairs]
        self._global_angular_slices = {
            key: slice(p * n_r + k * n_a, p * n_r + (k + 1) * n_a)
            for k, key in enumerate(triplets)
        }
        self._dim = s * n_r + p * n_a
        self._dim_global = p * n_r + s * p * n_a

    @property
    def species(self) -> tuple[int, ...]:
        return self._species

    @property
    def cutoff(self) -> float:
        return max(self.r_radial + self.n_sigma * self.sigma_radial, self.r_angular)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def dim_global(self) -> int:
        return self._dim_global

    @property
    def global_fixed_size(self) -> bool:
        """True: the global fingerprint scales with N and with the volume."""
        raise NotImplementedError

    @property
    def n_radial_bins(self) -> int:
        return self._n_radial

    @property
    def radial_slices(self) -> dict[int, slice]:
        """Atomic radial blocks, by neighbour species."""
        return dict(self._radial_slices)

    @property
    def angular_slices(self) -> dict[tuple[int, int], slice]:
        """Atomic angular blocks, by neighbour species pair (B <= C)."""
        return dict(self._angular_slices)

    @property
    def global_radial_slices(self) -> dict[tuple[int, int], slice]:
        """Global radial blocks, by species pair (A <= B)."""
        return dict(self._global_radial_slices)

    @property
    def global_angular_slices(self) -> dict[tuple[int, int, int], slice]:
        """Global angular blocks, by centre species A and pair (B <= C)."""
        return dict(self._global_angular_slices)

    # --- Atomic features ------------------------------------------------------

    def __call__(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Atomic features (@eq-radial, @eq-angular), shape (n_atoms, dim)."""
        check_cutoff(batch, self.cutoff)
        species_index = self._species_index(batch.numbers)
        d = edge_vectors(batch, pos, cell)
        r = d.norm(dim=1)
        n_atoms = pos.shape[0]
        radial = self._radial(batch.edge_index, r, species_index, n_atoms)
        angular = self._angular(batch.edge_index, d, r, species_index, n_atoms)
        return torch.cat([radial, self.eta_atomic * angular], dim=1)

    def _species_index(self, numbers: torch.Tensor) -> torch.Tensor:
        """The position of every atom's species in `species`."""
        known = torch.tensor(self._species, dtype=torch.int64)
        size = int(max(int(known.max()), int(numbers.max()) if numbers.numel() else 0))
        table = torch.full((size + 1,), -1, dtype=torch.int64)
        table[known] = torch.arange(len(self._species))
        index = table[numbers]
        if bool((index < 0).any()):
            unknown = sorted(set(numbers[index < 0].tolist()))
            raise ValueError(f"species {unknown} not in {self._species}")
        return index

    def _smeared(
        self, x: torch.Tensor, edges: torch.Tensor, sigma: float
    ) -> torch.Tensor:
        """erf((clip(edge - x)) / (σ√2)) / (2 erf(n_σ/√2)), shape (len(x), len(edges)).

        Differences of this between interval ends are @eq-smearing.
        """
        reach = self.n_sigma * sigma
        z = torch.clamp(edges.unsqueeze(0) - x.unsqueeze(1), -reach, reach)
        norm = 2 * math.erf(self.n_sigma / math.sqrt(2))
        return torch.erf(z / (sigma * math.sqrt(2))) / norm

    def _radial(
        self,
        edge_index: torch.Tensor,
        r: torch.Tensor,
        species_index: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        n_r, s = self._n_radial, len(self._species)
        keep = r < self.r_radial + self.n_sigma * self.sigma_radial
        centre, neighbour, r = edge_index[0][keep], edge_index[1][keep], r[keep]
        edges = torch.arange(n_r + 1, dtype=r.dtype) * self.bin_width
        cdf = self._smeared(r, edges, self.sigma_radial)
        weights = (cdf[:, 1:] - cdf[:, :-1]) / (
            4 * math.pi * r.unsqueeze(1) ** 2 * self.bin_width
        )
        rows = centre * s + species_index[neighbour]
        out = torch.zeros(n_atoms * s, n_r, dtype=r.dtype).index_add(0, rows, weights)
        return out.reshape(n_atoms, s * n_r)

    def _angular(
        self,
        edge_index: torch.Tensor,
        d: torch.Tensor,
        r: torch.Tensor,
        species_index: torch.Tensor,
        n_atoms: int,
    ) -> torch.Tensor:
        n_a, s, p = self.n_angular_bins, len(self._species), len(self._pairs)
        keep = r < self.r_angular
        centre, neighbour = edge_index[0][keep], edge_index[1][keep]
        d, r = d[keep], r[keep]
        first, second = _pairs_per_centre(centre, n_atoms)

        cos = (d[first] * d[second]).sum(dim=1) / (r[first] * r[second])
        theta = torch.arccos(torch.clamp(cos, -1 + COS_CLAMP, 1 - COS_CLAMP))
        width = math.pi / n_a
        edges = torch.arange(n_a + 1, dtype=r.dtype) * width
        direct = self._smeared(theta, edges, self.sigma_angular)
        below = self._smeared(theta, -edges, self.sigma_angular)
        above = self._smeared(theta, 2 * math.pi - edges, self.sigma_angular)
        weights = (
            (direct[:, 1:] - direct[:, :-1])
            + (below[:, :-1] - below[:, 1:])
            + (above[:, :-1] - above[:, 1:])
        )  # @eq-reflection
        fc = self._cutoff_function(r)
        weights = weights * (fc[first] * fc[second]).unsqueeze(1)

        b = species_index[neighbour[first]]
        c = species_index[neighbour[second]]
        lo, hi = torch.minimum(b, c), torch.maximum(b, c)
        pair = lo * s - lo * (lo - 1) // 2 + (hi - lo)
        rows = centre[first] * p + pair
        out = torch.zeros(n_atoms * p, n_a, dtype=r.dtype).index_add(0, rows, weights)
        return out.reshape(n_atoms, p * n_a)

    def _cutoff_function(self, r: torch.Tensor) -> torch.Tensor:
        """f_c (@eq-cutoff) for edges already shorter than r_angular."""
        x = r / self.r_angular
        g = self.gamma
        return 1 + g * x ** (g + 1) - (g + 1) * x**g

    # --- Global features ------------------------------------------------------

    def global_features(
        self, batch: Batch, pos: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """agox's global fingerprint (@eq-global), shape (n_graphs, dim_global)."""
        atomic = self(batch, pos, cell)
        graph = atom_graph(batch)
        n_graphs = cell.shape[0]
        s = len(self._species)

        volume = torch.linalg.det(cell).abs()
        lengths = cell.norm(dim=2).prod(dim=1)
        if bool((volume <= SINGULAR_VOLUME * lengths).any()):
            raise ValueError("the global fingerprint needs a cell with a volume")
        n = torch.bincount(graph, minlength=n_graphs).to(atomic.dtype)

        rows = graph * s + self._species_index(batch.numbers)
        sums = torch.zeros(n_graphs * s, self._dim, dtype=atomic.dtype)
        sums = sums.index_add(0, rows, atomic).reshape(n_graphs, s, self._dim)
        position = {z: k for k, z in enumerate(self._species)}

        blocks = []
        for a, b in self._pairs:
            block = sums[:, position[a], self._radial_slices[b]]
            if a != b:
                block = block + sums[:, position[b], self._radial_slices[a]]
            blocks.append((volume / n**2).unsqueeze(1) * block)
        angular_scale = (self.eta * volume / (self.eta_atomic * n**3)).unsqueeze(1)
        for centre in self._species:
            for pair in self._pairs:
                block = sums[:, position[centre], self._angular_slices[pair]]
                blocks.append(angular_scale * block)
        return torch.cat(blocks, dim=1)


def _pairs_per_centre(
    centre: torch.Tensor, n_atoms: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """All pairs (e, e') with e < e' of edges sharing a centre.

    `centre` must be sorted, as milestone 0's edges are. Pairs come grouped by
    centre, so a structure's pairs are the same alone and in a batch.
    """
    n_edges = centre.shape[0]
    counts = torch.bincount(centre, minlength=n_atoms)
    end = torch.cumsum(counts, dim=0)[centre]
    index = torch.arange(n_edges)
    n_later = end - index - 1
    first = torch.repeat_interleave(index, n_later)
    starts = torch.cumsum(n_later, dim=0) - n_later
    offset = torch.arange(first.shape[0]) - torch.repeat_interleave(starts, n_later)
    return first, first + offset + 1
