"""Criteria 1 and 2: agreement with scikit-learn for global units.

Isotropic Scale(RBF), ZeroMean and per-structure noise on Lennard-Jones
clusters, against GaussianProcessRegressor on the same global features.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF as SkRBF
from sklearn.gaussian_process.kernels import ConstantKernel, WhiteKernel
from torch_geometric.data import Batch

from gpmlip import (
    RBF,
    ExactInference,
    GlobalUnits,
    GPModel,
    Hyperparameter,
    Noise,
    OptimizationSettings,
    PerStructure,
    Scale,
    ZeroMean,
)
from tests.gp_structures import (
    MAX_CONDITION,
    batch_of,
    condition_number,
    labels,
    lj_clusters,
    lj_featurizer,
)

N_TRAIN = 20
RTOL_LML = 1e-8
RTOL_PREDICTION = 1e-8  # times std(y)
RTOL_HYPERPARAMETERS = 1e-3
MAX_CONDITION_OPTIMUM = 1e7
INTERIOR_MARGIN = 0.1  # in log θ


@pytest.fixture(scope="module")
def data() -> tuple[Batch, Batch, np.ndarray, np.ndarray, np.ndarray]:
    fz = lj_featurizer()
    train = batch_of(lj_clusters(N_TRAIN, seed=3), fz.cutoff)
    test = batch_of(lj_clusters(10, seed=4), fz.cutoff)
    x = fz.global_features(train, train.pos, train.cell).detach().numpy()
    xs = fz.global_features(test, test.pos, test.cell).detach().numpy()
    return train, test, x, xs, labels(train).numpy()


def explicit(value: float) -> Hyperparameter:
    return Hyperparameter(value, bounds=(value / 1e3, value * 1e3))


def global_model(lengthscale: float, scale: float, sigma: float) -> GPModel:
    kernel = Scale(RBF(lengthscale=explicit(lengthscale)), scale=explicit(scale))
    noise = Noise(energy=PerStructure(explicit(sigma)))
    return GPModel(lj_featurizer(), GlobalUnits(), kernel, ZeroMean(), noise)


@pytest.mark.parametrize("ell_factor", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("sigma_factor", [0.3, 1.0, 10.0])
def test_fixed_hyperparameters(
    data: tuple[Batch, Batch, np.ndarray, np.ndarray, np.ndarray],
    ell_factor: float,
    sigma_factor: float,
) -> None:
    train, test, x, xs, y = data
    distances = np.linalg.norm(x[:, None] - x[None], axis=-1)
    ell = float(np.median(distances[distances > 0])) * ell_factor
    scale = float(np.sqrt(np.mean(y**2)))
    sigma = 1e-2 * scale * sigma_factor

    sk_kernel = ConstantKernel(scale**2, "fixed") * SkRBF(ell, "fixed")
    reference = GaussianProcessRegressor(
        sk_kernel, alpha=sigma**2, optimizer=None, normalize_y=False
    ).fit(x, y)
    k = torch.as_tensor(sk_kernel(x) + sigma**2 * np.eye(len(y)))
    assert condition_number(k) <= MAX_CONDITION
    mean_ref, std_ref = reference.predict(xs, return_std=True)

    model = global_model(ell, scale, sigma)
    inference = ExactInference()
    posterior = inference.fit(model, train, optimize=False)
    lml = float(inference.log_marginal_likelihood(model, train))
    lml_ref = float(reference.log_marginal_likelihood_value_)
    assert abs(lml - lml_ref) <= RTOL_LML * abs(lml_ref)

    prediction = posterior.predict(test, forces=False)
    tolerance = RTOL_PREDICTION * float(np.std(y))
    assert np.max(np.abs(prediction["energy"].numpy() - mean_ref)) <= tolerance
    assert np.max(np.abs(prediction["energy_std"].numpy() - std_ref)) <= tolerance


def test_optimized(
    data: tuple[Batch, Batch, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    train, _, x, _, y = data
    kernel = Scale(RBF())
    model = GPModel(
        lj_featurizer(), GlobalUnits(), kernel, ZeroMean(), Noise(PerStructure())
    )
    inference = ExactInference(OptimizationSettings(restarts=0))
    inference.fit(model, train, optimize=False)  # resolves the auto start
    rbf = kernel.base
    assert isinstance(rbf, RBF)
    start = {
        "scale": kernel.scale,
        "lengthscale": rbf.lengthscale,
        "sigma": model.noise.energy.sigma,
    }
    initial = {k: float(h.value) for k, h in start.items()}
    bounds = {k: tuple(float(b) for b in h.bounds) for k, h in start.items()}

    posterior = inference.fit(model, train)
    assert posterior.report is not None
    assert len(posterior.report.starts) == 1
    lml = float(inference.log_marginal_likelihood(model, train))

    a0, (a_lo, a_hi) = initial["scale"], bounds["scale"]
    l0, (l_lo, l_hi) = initial["lengthscale"], bounds["lengthscale"]
    s0, (s_lo, s_hi) = initial["sigma"], bounds["sigma"]
    sk_kernel = ConstantKernel(a0**2, (a_lo**2, a_hi**2)) * SkRBF(
        l0, (l_lo, l_hi)
    ) + WhiteKernel(s0**2, (s_lo**2, s_hi**2))
    reference = GaussianProcessRegressor(
        sk_kernel, alpha=0.0, normalize_y=False, n_restarts_optimizer=0
    ).fit(x, y)
    lml_ref = float(reference.log_marginal_likelihood_value_)
    fitted = reference.kernel_
    optimum_ref = {
        "scale": math.sqrt(fitted.k1.k1.constant_value),
        "lengthscale": float(fitted.k1.k2.length_scale),
        "sigma": math.sqrt(fitted.k2.noise_level),
    }

    # Preconditions: an interior, well-conditioned optimum.
    for name, h in start.items():
        value = float(h.value)
        lo, hi = bounds[name]
        margin = min(math.log(value / lo), math.log(hi / value))
        assert margin >= INTERIOR_MARGIN, name
    assert condition_number(torch.as_tensor(fitted(x))) <= MAX_CONDITION_OPTIMUM

    assert lml >= lml_ref - RTOL_LML * max(1.0, abs(lml_ref))
    assert abs(lml - lml_ref) <= RTOL_LML * N_TRAIN
    for name, h in start.items():
        value, ref = float(h.value), optimum_ref[name]
        assert abs(value - ref) <= RTOL_HYPERPARAMETERS * ref, name
