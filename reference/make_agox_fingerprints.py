"""Reference global fingerprints from agox's Cython `Fingerprint`.

Run in the `agox` pixi environment, which has agox pinned to a commit and not
gpmlip:

    pixi run -e agox agox-reference

Writes reference/agox_fingerprints.npz, read by tests/test_vo_agox.py
(acceptance criterion 1 of docs/theory/01_valle_oganov.qmd). The structures
avoid agox's two known bugs: orthorhombic cells with wrapped positions
(deviation 4), and no triplet angle below n_σσ_θ (deviation 3). One
descriptor is built per structure, because agox fixes the cell, the number of
atoms and the bond types at construction (deviation 2).
"""

from __future__ import annotations

import itertools
from importlib.metadata import version
from pathlib import Path

import numpy as np
from agox.models.descriptors import Fingerprint
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list

OUTPUT = Path(__file__).parent / "agox_fingerprints.npz"

# agox's `Fingerprint` defaults, by agox's names. `nsigma` is fixed at 4 inside
# agox: `Fingerprint` does not pass it on to the Cython module.
PARAMETERS = {
    "rc1": 6.0,
    "rc2": 4.0,
    "binwidth": 0.2,
    "Nbins": 30,
    "sigma1": 0.2,
    "sigma2": 0.2,
    "gamma": 2,
    "eta": 20,
    "nsigma": 4,
}
A, B = 29, 79


def cscl(seed: int) -> Atoms:
    """Two species on a CsCl lattice, a = 3.0 Å, 2×1×1, rattled."""
    atoms = Atoms(
        numbers=[A, B],
        positions=[[0.0, 0.0, 0.0], [1.5, 1.5, 1.5]],
        cell=[3.0, 3.0, 3.0],
        pbc=True,
    ).repeat((2, 1, 1))
    atoms.rattle(stdev=0.05, seed=seed)
    atoms.wrap()
    return atoms


def cluster(seed: int) -> Atoms:
    """Five atoms of two species, at least 2 Å apart, in a 14 Å box."""
    rng = np.random.default_rng(seed)
    while True:
        positions = rng.uniform(-2.5, 2.5, size=(5, 3))
        d = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
        if np.min(d[np.triu_indices(5, 1)]) >= 2.0:
            break
    return Atoms(
        numbers=[A, B, A, B, A], positions=positions + 7.0, cell=[14.0] * 3, pbc=False
    )


def slab(seed: int) -> Atoms:
    """Two simple-cubic layers 3 Å apart, periodic in x and y, rattled."""
    positions = [
        [3.0 * i, 3.0 * j, 3.0 * k + 8.0]
        for i in range(2)
        for j in range(2)
        for k in range(2)
    ]
    atoms = Atoms(
        numbers=[A] * 8,
        positions=positions,
        cell=[6.0, 6.0, 20.0],
        pbc=[True, True, False],
    )
    atoms.rattle(stdev=0.05, seed=seed)
    atoms.wrap()
    return atoms


def min_triplet_angle(atoms: Atoms) -> float:
    i, d = neighbor_list("iD", atoms, PARAMETERS["rc2"])
    smallest = np.pi
    for centre in range(len(atoms)):
        vectors = d[i == centre]
        for u, v in itertools.combinations(vectors, 2):
            cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
            smallest = min(smallest, float(np.arccos(np.clip(cos, -1, 1))))
    return smallest


def safe(build: object) -> Atoms:
    """The first seed whose structure stays clear of agox's reflection bug."""
    assert callable(build)
    limit = PARAMETERS["nsigma"] * PARAMETERS["sigma2"] + 0.01
    for seed in range(1000):
        atoms = build(seed)
        if min_triplet_angle(atoms) >= limit:
            return atoms
    raise RuntimeError("no structure found")


def block_keys(descriptor: Fingerprint) -> tuple[np.ndarray, np.ndarray]:
    """agox's radial (A, B) and angular (A, B, C) keys, in agox's block order."""
    module = descriptor.cython_module
    types = list(module.atomic_types)
    n = len(types)
    radial = np.asarray(module.bondtypes_2body).reshape(n, n)
    angular = np.asarray(module.bondtypes_3body).reshape(n, n, n)
    radial_keys = sorted(
        (radial[p, q], types[p], types[q])
        for p in range(n)
        for q in range(n)
        if radial[p, q] >= 0
    )
    angular_keys = sorted(
        (angular[p, q, r], types[p], types[q], types[r])
        for p in range(n)
        for q in range(n)
        for r in range(n)
        if angular[p, q, r] >= 0
    )
    return (
        np.array([k[1:] for k in radial_keys], dtype=np.int64).reshape(-1, 2),
        np.array([k[1:] for k in angular_keys], dtype=np.int64).reshape(-1, 3),
    )


def line() -> Atoms:
    """Three atoms on a straight line: triplets at exactly θ = 0 and π."""
    positions = [[5.0, 5.0, 5.0], [7.0, 5.0, 5.0], [7.5, 5.0, 5.0]]
    return Atoms(numbers=[A] * 3, positions=positions, cell=[15.0] * 3, pbc=False)


def fcc_cubic() -> Atoms:
    """Dense fcc, a = 3.61 Å: 16 % of its triplets are within n_σσ_θ of 0."""
    atoms: Atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    return atoms


def fcc_primitive(skew: int) -> Atoms:
    """The one-atom fcc cell, its second vector replaced by a2 + skew·a1.

    Every skew gives the same crystal; agox searches too few neighbouring
    cells when the cell is skewed (deviation 4).
    """
    atoms: Atoms = bulk("Cu", "fcc", a=3.61)
    cell = atoms.cell.array.copy()
    cell[1] = cell[1] + skew * cell[0]
    atoms.set_cell(cell)
    return atoms


def record(data: dict[str, np.ndarray], name: str, atoms: Atoms) -> None:
    arguments = {k: v for k, v in PARAMETERS.items() if k != "nsigma"}
    descriptor = Fingerprint.from_atoms(atoms, **arguments)
    assert descriptor.cython_module.nsigma == PARAMETERS["nsigma"]
    radial_keys, angular_keys = block_keys(descriptor)
    data[f"{name}/numbers"] = atoms.numbers
    data[f"{name}/positions"] = atoms.positions
    data[f"{name}/cell"] = atoms.cell.array
    data[f"{name}/pbc"] = atoms.pbc
    data[f"{name}/features"] = np.asarray(descriptor.cython_module.get_feature(atoms))
    data[f"{name}/radial_keys"] = radial_keys
    data[f"{name}/angular_keys"] = angular_keys
    print(f"{name}: {len(atoms)} atoms, {data[f'{name}/features'].size} features")


def main() -> None:
    # Criterion 1: structures that avoid both agox bugs.
    structures = {"cscl": safe(cscl), "cluster": safe(cluster), "slab": safe(slab)}
    # The validation document: structures that show the bugs.
    extra = {
        "line": line(),
        "fcc_cubic": fcc_cubic(),
        "fcc_primitive": fcc_primitive(0),
        "fcc_skewed": fcc_primitive(3),
    }
    data: dict[str, np.ndarray] = {
        "names": np.array(list(structures)),
        "extra_names": np.array(list(extra)),
        "parameter_names": np.array(list(PARAMETERS)),
        "parameters": np.array([float(v) for v in PARAMETERS.values()]),
        "agox_version": np.array(version("agox")),
    }
    for name, atoms in structures.items():
        cell = atoms.cell.array
        assert np.allclose(cell, np.diag(np.diag(cell))), "orthorhombic cells only"
        record(data, name, atoms)
    for name, atoms in extra.items():
        record(data, name, atoms)
    np.savez(OUTPUT, **data)
    print(f"wrote {OUTPUT}, agox {version('agox')}")


if __name__ == "__main__":
    main()
