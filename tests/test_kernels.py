"""Criterion 4: kernel values against direct formulas.

Each kernel equals its definition evaluated with explicit differences (not the
expansion), is positive semidefinite on test data, and has the mixed second
derivative of the direct formula at coincident points.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch
from sklearn.gaussian_process.kernels import RBF as SkRBF

from gpmlip import (
    RBF,
    Hyperparameter,
    Kernel,
    NormalizedDot,
    Scale,
    SpeciesKernel,
    valle_oganov_blocks,
)
from tests.gp_structures import (
    CU,
    batch_of,
    cuau_cells,
    cuau_featurizer,
    lj_clusters,
    lj_featurizer,
)

RTOL_VALUES = 1e-12  # relative to the largest kernel value
RTOL_PSD = 1e-12
RTOL_MIXED = 1e-10

Direct = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
]


def atomic_data() -> tuple[torch.Tensor, torch.Tensor, list[slice]]:
    fz = cuau_featurizer()
    batch = batch_of(cuau_cells(6, seed=11), fz.cutoff)
    x = fz(batch, batch.pos, batch.cell).detach()
    return x, batch.numbers.clone(), valle_oganov_blocks(fz)


def block_lengthscales(x: torch.Tensor, blocks: list[slice]) -> torch.Tensor:
    """Distinct length scales: the block's median distance times a factor."""
    out = []
    for b, block in enumerate(blocks):
        d = torch.pdist(x[:, block])
        d = d[d > 0]
        median = float(d.median()) if len(d) else 1.0
        out.append(median * (0.5 + 0.25 * b))
    return torch.tensor(out, dtype=torch.float64)


def direct_rbf(blocks: list[slice], ell: torch.Tensor) -> Direct:
    def k(
        x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        diff = x1[:, None, :] - x2[None, :, :]
        total = torch.zeros(diff.shape[:2], dtype=x1.dtype)
        for b, block in enumerate(blocks):
            total = total + (diff[..., block] ** 2).sum(-1) / ell[b] ** 2
        return torch.exp(-0.5 * total)

    return k


def direct_dot(zeta: int) -> Direct:
    def k(
        x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        n1 = x1.norm(dim=1)[:, None]
        n2 = x2.norm(dim=1)[None, :]
        cosine: torch.Tensor = (x1 @ x2.T) / (n1 * n2)
        return cosine**zeta

    return k


def direct_species(base: Direct, species: tuple[int, ...], a: torch.Tensor) -> Direct:
    def k(
        x1: torch.Tensor, z1: torch.Tensor, x2: torch.Tensor, z2: torch.Tensor
    ) -> torch.Tensor:
        index = {z: i for i, z in enumerate(species)}
        a1 = a[torch.tensor([index[int(z)] for z in z1])]
        a2 = a[torch.tensor([index[int(z)] for z in z2])]
        same = (z1[:, None] == z2[None, :]).to(x1.dtype)
        return same * a1[:, None] * a2[None, :] * base(x1, z1, x2, z2)

    return k


def explicit(value: float | torch.Tensor) -> Hyperparameter:
    return Hyperparameter(value, bounds=(1e-4, 1e4))


def check_values(
    kernel: Kernel, direct: Direct, x: torch.Tensor, z: torch.Tensor
) -> None:
    half = len(x) // 2
    for x1, z1, x2, z2 in ((x, z, x, z), (x[:half], z[:half], x[half:], z[half:])):
        got = kernel(x1, z1, x2, z2).detach()
        want = direct(x1, z1, x2, z2)
        assert got.shape == want.shape
        assert got.dtype == torch.float64
        scale = float(want.abs().max())
        assert scale > 0
        assert float((got - want).abs().max()) <= RTOL_VALUES * scale


def check_psd(kernel: Kernel, x: torch.Tensor, z: torch.Tensor) -> None:
    k = kernel(x, z, x, z).detach()
    assert torch.allclose(k, k.T, rtol=0, atol=RTOL_VALUES * float(k.abs().max()))
    eigenvalues = torch.linalg.eigvalsh(0.5 * (k + k.T))
    assert float(eigenvalues[0]) >= -RTOL_PSD * float(eigenvalues[-1])


def mixed_at_coincident(
    k: Direct | Kernel,
    x: torch.Tensor,
    z: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """vᵀ (∂²k/∂x∂x′) w at x = x′ = x_u, for every unit u, with two leaves."""
    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    diagonal = k(x1, z, x2, z).diagonal().sum()
    (g1,) = torch.autograd.grad(diagonal, x1, create_graph=True)
    (g2,) = torch.autograd.grad((g1 * v).sum(), x2)
    return (g2 * w).sum(dim=1)


def check_mixed(
    kernel: Kernel, direct: Direct, x: torch.Tensor, z: torch.Tensor
) -> None:
    generator = torch.Generator().manual_seed(0)
    for _ in range(3):
        v = torch.randn(x.shape, generator=generator, dtype=torch.float64)
        w = torch.randn(x.shape, generator=generator, dtype=torch.float64)
        got = mixed_at_coincident(kernel, x, z, v, w)
        want = mixed_at_coincident(direct, x, z, v, w)
        scale = float(want.abs().max())
        assert scale > 0
        assert float((got - want).abs().max()) <= RTOL_MIXED * scale


def test_block_rbf() -> None:
    x, z, blocks = atomic_data()
    ell = block_lengthscales(x, blocks)
    assert len(set(ell.tolist())) == len(blocks)
    kernel = RBF(blocks=blocks, lengthscale=explicit(ell))
    direct = direct_rbf(blocks, ell)
    check_values(kernel, direct, x, z)
    check_psd(kernel, x, z)
    check_mixed(kernel, direct, x, z)

    # scikit-learn's anisotropic RBF, with the length scales repeated per block.
    per_dim = np.empty(x.shape[1])
    for b, block in enumerate(blocks):
        per_dim[block] = float(ell[b])
    reference = torch.as_tensor(SkRBF(per_dim)(x.numpy()))
    got = kernel(x, z, x, z).detach()
    assert float((got - reference).abs().max()) <= RTOL_VALUES * float(reference.max())


def test_isotropic_rbf_and_centring() -> None:
    fz = lj_featurizer()
    batch = batch_of(lj_clusters(10, seed=3), fz.cutoff)
    x = fz.global_features(batch, batch.pos, batch.cell).detach()
    z = torch.zeros(len(x), dtype=torch.int64)
    ell = float(torch.pdist(x).median())
    kernel = RBF(lengthscale=explicit(ell))
    direct = direct_rbf(
        [slice(0, x.shape[1])], torch.tensor([ell], dtype=torch.float64)
    )
    check_values(kernel, direct, x, z)
    check_psd(kernel, x, z)
    check_mixed(kernel, direct, x, z)
    centred = RBF(lengthscale=explicit(ell), centre=x.mean(dim=0))
    check_values(centred, direct, x, z)


def test_valle_oganov_blocks_partition_the_features() -> None:
    fz = cuau_featurizer()
    for global_, dim, slices in (
        (False, fz.dim, [*fz.radial_slices.values(), *fz.angular_slices.values()]),
        (
            True,
            fz.dim_global,
            [*fz.global_radial_slices.values(), *fz.global_angular_slices.values()],
        ),
    ):
        blocks = valle_oganov_blocks(fz, global_=global_)
        assert blocks == sorted(slices, key=lambda s: s.start)
        assert blocks[0].start == 0 and blocks[-1].stop == dim
        for a, b in zip(blocks[:-1], blocks[1:], strict=True):
            assert a.stop == b.start


def test_species_kernel() -> None:
    x, z, blocks = atomic_data()
    assert set(z.tolist()) == {29, 79}
    ell = block_lengthscales(x, blocks)
    a = torch.tensor([0.7, 1.9], dtype=torch.float64)
    species = (29, 79)
    kernel = SpeciesKernel(
        RBF(blocks=blocks, lengthscale=explicit(ell)), species, explicit(a)
    )
    direct = direct_species(direct_rbf(blocks, ell), species, a)
    check_values(kernel, direct, x, z)
    check_psd(kernel, x, z)
    check_mixed(kernel, direct, x, z)
    # Different species are uncorrelated.
    k = kernel(x, z, x, z).detach()
    assert bool((k[z[:, None] != z[None, :]] == 0).all())
    assert bool((z == CU).any())


@pytest.mark.parametrize("zeta", [1, 2, 3])
def test_normalized_dot(zeta: int) -> None:
    x, z, _ = atomic_data()
    kernel = NormalizedDot(zeta)
    direct = direct_dot(zeta)
    check_values(kernel, direct, x, z)
    check_psd(kernel, x, z)
    check_mixed(kernel, direct, x, z)


def test_scale_sum_product() -> None:
    x, z, blocks = atomic_data()
    ell = block_lengthscales(x, blocks)
    rbf_direct = direct_rbf(blocks, ell)
    dot_direct = direct_dot(2)

    def rbf() -> RBF:
        return RBF(blocks=blocks, lengthscale=explicit(ell))

    scaled = Scale(rbf(), explicit(1.7))
    cases: list[tuple[Kernel, Direct]] = [
        (scaled, lambda *args: 1.7**2 * rbf_direct(*args)),
        (rbf() + NormalizedDot(2), lambda *args: rbf_direct(*args) + dot_direct(*args)),
        (rbf() * NormalizedDot(2), lambda *args: rbf_direct(*args) * dot_direct(*args)),
    ]
    for kernel, direct in cases:
        check_values(kernel, direct, x, z)
        check_psd(kernel, x, z)
        check_mixed(kernel, direct, x, z)
