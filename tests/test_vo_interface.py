"""Criteria 7, 8 and 9: interface, batching and precision, edge cases."""

from __future__ import annotations

import itertools

import pytest
import torch
from ase import Atoms

from gpmlip import Featurizer, GlobalFeaturizer, StructureGraph, ValleOganov
from tests.structures import single_batch
from tests.vo_structures import (
    N_ANGULAR_BINS,
    N_SIGMA,
    R_ANGULAR,
    R_RADIAL,
    SIGMA_RADIAL,
    A,
    B,
    atomic,
    batch_of,
    cluster,
    cscl,
    featurizer,
    global_,
    slab,
    triclinic_pair,
)

# --- Criterion 7: interface ---------------------------------------------------


def test_protocols() -> None:
    fz = featurizer()
    assert isinstance(fz, Featurizer)
    assert isinstance(fz, GlobalFeaturizer)
    assert fz.species == (A, B)


def test_species_are_sorted() -> None:
    assert ValleOganov([B, A]).species == (A, B)


def test_cutoff() -> None:
    assert featurizer().cutoff == max(R_RADIAL + N_SIGMA * SIGMA_RADIAL, R_ANGULAR)
    assert featurizer(n_sigma=8.0).cutoff == pytest.approx(R_RADIAL + 8 * SIGMA_RADIAL)


def test_dimensions() -> None:
    n_r = round(R_RADIAL / 0.2)
    for species in [(A,), (A, B), (1, 6, 8)]:
        s = len(species)
        fz = ValleOganov(species)
        assert fz.n_radial_bins == n_r
        assert fz.dim == s * n_r + s * (s + 1) // 2 * N_ANGULAR_BINS
        assert (
            fz.dim_global
            == s * (s + 1) // 2 * n_r + s * s * (s + 1) // 2 * N_ANGULAR_BINS
        )


def test_block_slices_tile_the_features_in_order() -> None:
    species = (1, 6, 8)
    fz = ValleOganov(species)
    pairs = list(itertools.combinations_with_replacement(species, 2))
    atomic_order = [fz.radial_slices[z] for z in species] + [
        fz.angular_slices[p] for p in pairs
    ]
    global_order = [fz.global_radial_slices[p] for p in pairs] + [
        fz.global_angular_slices[(c, *p)] for c in species for p in pairs
    ]
    for order, dim in ((atomic_order, fz.dim), (global_order, fz.dim_global)):
        assert order[0].start == 0
        for first, second in itertools.pairwise(order):
            assert first.stop == second.start
        assert order[-1].stop == dim
    assert list(fz.radial_slices) == list(species)
    assert list(fz.angular_slices) == pairs
    assert list(fz.global_radial_slices) == pairs
    assert list(fz.global_angular_slices) == [(c, *p) for c in species for p in pairs]


def test_radial_bin_count_tolerates_rounding() -> None:
    assert (
        ValleOganov([A], r_radial=2.1, bin_width=0.3).n_radial_bins == 7
    )  # 2.1/0.3 = 7.000000000000001


@pytest.mark.parametrize(
    "parameters",
    [
        {"r_radial": 6.1, "bin_width": 0.2},  # r_r / Δ not an integer
        {"r_radial": 5.0, "bin_width": 0.3},
        {"sigma_angular": 0.8},  # n_σ σ_θ = 3.2 > π
        {"gamma": 0.0},
        {"gamma": 0.5},
    ],
)
def test_invalid_parameters(parameters: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ValleOganov([A], **parameters)  # type: ignore[arg-type]  # values are floats by construction


def test_graph_with_a_shorter_cutoff_is_rejected() -> None:
    fz = featurizer()
    batch = batch_of([cscl(0)], fz.cutoff - 0.1)
    with pytest.raises(ValueError):
        fz(batch, batch.pos, batch.cell)
    with pytest.raises(ValueError):
        fz.global_features(batch, batch.pos, batch.cell)


def test_unknown_species_is_rejected() -> None:
    fz = featurizer(species=(A,))
    batch = batch_of([cscl(0)], fz.cutoff)
    with pytest.raises(ValueError):
        fz(batch, batch.pos, batch.cell)


def test_global_features_need_a_volume() -> None:
    atoms = cluster(0)
    atoms.set_cell([0.0, 0.0, 0.0])
    fz = featurizer()
    batch = single_batch(StructureGraph.from_atoms(atoms, fz.cutoff))
    fz(batch, batch.pos, batch.cell)  # atomic features need no volume
    with pytest.raises(ValueError):
        fz.global_features(batch, batch.pos, batch.cell)


# --- Criterion 8: batching and precision -------------------------------------------


def test_batched_equals_one_at_a_time() -> None:
    structures = [cscl(2), cluster(2), slab(2), triclinic_pair(2)]
    fz = featurizer()
    batch = batch_of(structures, fz.cutoff)
    batched = fz(batch, batch.pos, batch.cell).detach()
    batched_global = fz.global_features(batch, batch.pos, batch.cell).detach()
    assert batched.dtype == torch.float64
    assert batched_global.dtype == torch.float64
    assert batched.shape == (sum(len(a) for a in structures), fz.dim)
    assert batched_global.shape == (len(structures), fz.dim_global)
    one_at_a_time = torch.cat([atomic(fz, a) for a in structures])
    assert torch.equal(batched, one_at_a_time)
    assert torch.equal(
        batched_global, torch.stack([global_(fz, a) for a in structures])
    )


# --- Criterion 9: edge cases ------------------------------------------------------


def test_single_atom() -> None:
    atoms = Atoms(numbers=[A], positions=[[5.0, 5.0, 5.0]], cell=[10.0] * 3)
    fz = featurizer()
    assert torch.all(atomic(fz, atoms) == 0)
    assert torch.all(global_(fz, atoms) == 0)


def test_dimer_has_no_angular_features() -> None:
    atoms = Atoms(
        numbers=[A, B], positions=[[5.0, 5.0, 5.0], [7.3, 5.0, 5.0]], cell=[12.0] * 3
    )
    fz = featurizer()
    a = atomic(fz, atoms)
    for s in fz.angular_slices.values():
        assert torch.all(a[:, s] == 0)
    assert a.abs().max() > 0


def test_absent_species_have_zero_blocks() -> None:
    atoms = slab(0)  # species A only
    fz = featurizer()
    a, g = atomic(fz, atoms), global_(fz, atoms)
    assert torch.all(a[:, fz.radial_slices[B]] == 0)
    for (p, q), s in fz.angular_slices.items():
        if B in (p, q):
            assert torch.all(a[:, s] == 0)
    for key2, s in fz.global_radial_slices.items():
        if B in key2:
            assert torch.all(g[s] == 0)
    for key3, s in fz.global_angular_slices.items():
        if B in key3:
            assert torch.all(g[s] == 0)
    assert a.abs().max() > 0
