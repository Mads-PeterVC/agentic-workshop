"""Criterion 1: the global fingerprint equals agox's Cython `Fingerprint`.

The reference values come from reference/make_agox_fingerprints.py, run with
agox in the `agox` pixi environment. See docs/theory/01_valle_oganov.qmd.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from gpmlip import ValleOganov
from tests.vo_structures import global_, max_abs, triplets

REFERENCE = Path(__file__).parent.parent / "reference" / "agox_fingerprints.npz"
RTOL_AGOX = 1e-12  # times the largest feature value


def load() -> dict[str, np.ndarray]:
    with np.load(REFERENCE) as data:
        return {key: data[key] for key in data.files}


def structure_names() -> list[str]:
    data = load()
    return [str(name) for name in data["names"]]


def reference_atoms(data: dict[str, np.ndarray], name: str) -> Atoms:
    return Atoms(
        numbers=data[f"{name}/numbers"],
        positions=data[f"{name}/positions"],
        cell=data[f"{name}/cell"],
        pbc=data[f"{name}/pbc"],
    )


def parameters(data: dict[str, np.ndarray]) -> dict[str, float]:
    """agox's parameters, by agox's names."""
    names, values = data["parameter_names"], data["parameters"]
    return {str(k): float(v) for k, v in zip(names, values, strict=True)}


def featurizer_from(data: dict[str, np.ndarray], atoms: Atoms) -> ValleOganov:
    p = parameters(data)
    return ValleOganov(
        sorted({int(z) for z in atoms.numbers}),
        r_radial=p["rc1"],
        bin_width=p["binwidth"],
        sigma_radial=p["sigma1"],
        r_angular=p["rc2"],
        n_angular_bins=int(p["Nbins"]),
        sigma_angular=p["sigma2"],
        gamma=p["gamma"],
        eta=p["eta"],
        n_sigma=p["nsigma"],
    )


def test_reference_data_exists() -> None:
    assert REFERENCE.exists(), "run `pixi run -e agox agox-reference`"
    assert len(structure_names()) >= 3


@pytest.mark.parametrize("name", ["cscl", "cluster", "slab"])
def test_global_fingerprint_equals_agox(name: str) -> None:
    data = load()
    atoms = reference_atoms(data, name)
    fz = featurizer_from(data, atoms)
    reference = data[f"{name}/features"]
    tolerance = RTOL_AGOX * max_abs(reference)

    # The structure avoids agox's reflection bug at θ = 0 (deviation 3).
    p = parameters(data)
    angles = [np.arccos(np.clip(c, -1, 1)) for _, _, c in triplets(atoms, p["rc2"])]
    assert min(angles) >= p["nsigma"] * p["sigma2"]

    ours = global_(fz, atoms).numpy()
    n_bins_r = fz.n_radial_bins
    n_bins_a = int(p["Nbins"])
    covered = np.zeros(fz.dim_global, dtype=bool)

    offset = 0
    for a, b in data[f"{name}/radial_keys"]:
        key = (int(a), int(b))
        s = fz.global_radial_slices[key]
        np.testing.assert_allclose(
            ours[s], reference[offset : offset + n_bins_r], rtol=0, atol=tolerance
        )
        covered[s] = True
        offset += n_bins_r
    for a, b, c in data[f"{name}/angular_keys"]:
        key3 = (int(a), int(b), int(c))
        s = fz.global_angular_slices[key3]
        np.testing.assert_allclose(
            ours[s], reference[offset : offset + n_bins_a], rtol=0, atol=tolerance
        )
        covered[s] = True
        offset += n_bins_a
    assert offset == reference.size

    # Blocks agox drops are identically zero in gpmlip (deviation 1).
    assert np.all(ours[~covered] == 0.0)
