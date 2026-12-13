# Review — `docs/theory/02_exact_gp_energies.qmd` (Milestone 2, exact GP on energies)

I reviewed the theory post before implementation. No gpmlip GP code exists yet, so I wrote a
minimal throwaway torch GP that follows the post's equations (`gp.py`). It uses gpmlip only for
graphs, `ValleOganov`, `lennard_jones` and `energy_and_derivatives`. With it I checked every
formula against dense references, scikit-learn and finite differences, and measured the tolerances
the post leaves to the review. agox-chg was read, not run. The clone is at commit 1ad6899, and line
numbers below refer to `src/agox_chg/`. To settle the sign of `uncertainty_forces` I also read
agox's own `GPR` and `LCB` in the repository's `agox` pixi environment.

Environment: Python 3.13.18, torch 2.15.0, ase 3.30.0, numpy 2.5.5, scipy 1.18.1, float64,
macOS arm64 with 24 GB of memory. scikit-learn 1.10.0 was installed with `uv pip install --target`
into the reviewer's scratch directory, not into the repository. Scripts are in the reviewer's
scratch directory (`review02/`): `gp.py`, then `exp1_dense.py`, `exp2_sklearn.py`,
`exp3_lbfgs_stop.py`, `exp3b_cond_at_opt.py`, `exp4_transform.py`, `exp5_bounds_restarts.py`,
`exp6_chol_fail.py`, `exp7_clamp.py`, `exp8_fd.py`, `exp9_memory.py`, `exp10_auto.py`,
`exp11_box.py`, `exp12_cost.py`, `exp13_permute.py`, `exp14_psd.py`, `exp15_lml_grad.py` and
`exp16_generic_forcevar.py`. Test data are as the post proposes. Global units use rattled 7-atom
argon clusters in a 20 Å box with gpmlip's Lennard-Jones. Species and atomic units use 8-atom fcc
Cu–Au cells of random composition with ASE's EMT. All use `ValleOganov` with $n_\sigma = 8$.

**The model is right.** These all hold, against dense formulas to ≤ 6e-15 and against finite
differences well inside the proposed tolerances:
- \@eq-prior-cov with weights, and the marginal likelihood \@eq-lml;
- the posterior mean and covariance, \@eq-mean and \@eq-cov;
- the energy-std gradient;
- the exact force variance \@eq-force-var.

scikit-learn agrees with the fixed-hyperparameter model to ≤ 1.6e-11 relative at κ(K) ≤ 1.8e6.
The post's critique of agox-chg's energy variance is confirmed by reading and by numbers. The
uncentred expanded distance is already accurate enough.

Four problems must be fixed before tests are written:
- clamping the expanded squared distance at zero silently zeroes the kernel's second derivative at
  coincident points, so the exact force variance is wrong by up to 100 %, and milestone 3's
  force–force covariance would be too (A1);
- `energy_std_gradient` has the *opposite* sign to agox's and agox-chg's `uncertainty_forces` (A2);
- \@eq-transform saturates in float64 for |u| ≳ 37, so criterion 9 fails as written (A3);
- the test data all have one $N$, so the noise models and every use of $N_s$ go untested (A8).

The most consequential API choice is C1. Make the posterior's energy **cross-covariance** the
primitive, and derive the force variance from it by the two-leaf mixed derivative. That is one
routine for every later posterior type, and it is the same machinery milestone 3 needs.

## 0. What was verified

| Claim in the post | How checked | Result |
|---|---|---|
| \@eq-prior-cov with weights; \@eq-lml with $n$ in the constant | `exp1_dense.py`: segment sums vs dense $W K_{UU} W^\top$ and `MultivariateNormal.log_prob`; 30 Cu–Au structures, species (U=55) and atomic (U=240) units, species kernel, 5 block length scales, all three noise models | LML agrees to ≤ 1.1e-15 relative |
| \@eq-mean, \@eq-cov | same script, against `torch.linalg.solve` | mean 4.6e-15, covariance 6.1e-15 relative |
| "Noise models equal up to a rescaling of σ at fixed $N$" | `exp1_dense.py` | identical LML for all three. This is also why the test data cannot tell them apart (A8) |
| agox-chg's energy variance: $\sum_u w_u \operatorname{var}\varepsilon_u$ with no cross terms | reading `additive_strategy.py:37-38` (`var = L @ diag(k0 - Lk K⁻¹ Lkᵀ)`); numbers in `exp1_dense.py` | **confirmed**. On 6 test structures it is off by factors of 0.13–3.2 (species) and 0.16–4.2 (atomic). The prior variance is wrong by up to 8× |
| agox-chg's log 2π term uses the number of units | `additive_strategy.py:52`, `full_strategy_aggr.py:73` | confirmed; 23 nats (species) and 193 nats (atomic) on 30 structures; gradient unchanged |
| agox-chg's unit-level `Noise` gives $\sum_u w_u^2\sigma^2$, plus a fixed strategy noise | `kernels/noise.py:11-16` (`X1 is X2`), `base_strategy.py:11-12`, `model_builder.py:15,70` | confirmed. The `X1 is X2` test is also true at prediction (`k0 = kernel(X, X)`), so agox-chg's *predicted* variance includes the unit noise (B10) |
| agox-chg clips bounds, uses Adam with restarts, dense `block_diag` weights, `cholesky_inverse` | `base_kernel.py:82`, `base_strategy.py:55`, `torch_gpr.py:15`, `solvers.py:66` | confirmed. Its LML uses `cholesky_solve`; only predictions use the explicit inverse |
| `uncertainty_forces` "is agox-chg's" `energy_std_gradient` | `modules/chg/delta_chg_inherit.py:181-185`; agox `models/GPR/GPR.py:257-261`; agox `acquisitors/LCB.py:73` | **opposite sign** (A2) |
| `Composition` prior | `prior/composition.py:24`; `model_builder.py:208-212` | min-norm least squares, via `pinv(FᵀF)Fᵀy`. An absent species silently gets β = 0. Only wired for the ORB model |
| `energy_std_gradient` = ∂var/∂r / (2σ) | `exp8_fd.py`: autograd vs central FD of `energy_std`, h = 1e-5 Å | error/tolerance ≤ 6e-3 away from training data, but 0.48 near it (B9) |
| \@eq-force-var (prior mixed derivative with two leaves − ‖∂v‖²) | `exp8_fd.py`: vs the second difference of the posterior covariance, h = 1e-4 Å, 4 cases × {away, near} | agrees, error/tolerance ≤ 0.13. The second term is 27–90 % of the first, so the test is not vacuous |
| Same, as one mixed derivative of the posterior cross-covariance | `exp16_generic_forcevar.py` | identical to 1.3e-15, and faster (C1) |
| Expanded squared distance "gradient at coincident points is 0" | `exp7_clamp.py` | first derivative correct. **Second derivative is zeroed by the clamp** whenever rounding gives d² < 0. That is 31–54 % of the diagonal on VO features (A1) |
| Centring: "keeps the cancellation small" | `exp2_sklearn.py`, `exp7_clamp.py`: centred, uncentred and direct difference vs scikit-learn | for VO features centring changes nothing at the tolerance's scale. Uncentred errors ≤ 3e-12 at κ ≤ 1.8e6 (C8) |
| Criterion 1 tolerance 1e-8 | `exp2_sklearn.py`, 7 hyperparameter sets, κ(K) from 36 to 2e8 | at κ ≤ 1.8e6: LML ≤ 1.6e-11 relative, mean ≤ 6.8e-12·std(y), std ≤ 6.6e-14·std(y). Margin over 600×. The post's estimate κε ≈ 2e-10 is a valid bound |
| Criterion 2 tolerances (LML 1e-6, θ 1e-3, ≥ sklearn) | `exp2_sklearn.py`, `exp3b_cond_at_opt.py` at n = 20, 40, 100, 200 | θ agree to 2e-6 – 1.2e-4. LML to 1e-12 relative, but the torch value is *below* sklearn's in 2 of 4 runs (A6). κ(K) at the optimum is 8.8e5 – 2e8 (A6) |
| L-BFGS "reaches the optimum to a gradient tolerance" | `exp3_lbfgs_stop.py` | **no**. It stops on `tolerance_change` at max\|g\| = 8.1e-6, and stalls at 2.3e-7 with `tolerance_change = 0` (A5) |
| "At a bound u grows without limit and the run ends at max_iter" | `exp5_bounds_restarts.py`, ℓ's upper bound set below the optimum | **no**. Stops after 37 iterations at u = 22, θ within 1.4e-9 of the bound in log (A4) |
| \@eq-transform: inside bounds, ∂θ/∂u > 0, round trip 1e-12 | `exp4_transform.py`, three bound pairs, u ∈ [−50, 50] | round trip ≤ 3.1e-15 ✓. **θ = lo exactly, or θ > hi by an ulp, for \|u\| ≥ 37–40; dθ/du = 0 exactly for u ≥ 37** (A3) |
| LML gradient vs FD (criterion 9) | `exp15_lml_grad.py` | h = 1e-4: 2.1e-8 relative away from the optimum, 7.5e-6 near it (B8) |
| Noise lower bound keeps K factorizable; restarts | `exp6_chol_fail.py`: 200 log-uniform draws in the auto bounds box per case; `exp5_bounds_restarts.py`: 30 optimized restarts | no Cholesky failure, for global units at n = 100 and 300 and for species and atomic units at n = 100 (U = 800). Up to 5 % of draws have κ > 1e12. Restarts find local optima: noise → lower bound (LML 163.8 vs 188.4), ℓ at the upper bound (125.7) |
| Auto heuristics (OQ4) | `exp2_sklearn.py`, `exp10_auto.py` | LJ global: optimum ℓ, a 19×, σ 7.7× the auto values. Cu–Au: ℓ 4–100×, a 4.5–37×, **σ at its lower bound** (noise-free EMT, κ ≈ 6.7e7). 2 of 5 block length scales hit the 100× upper bound (D4, D8, D9) |
| Global units: fixed $N$ suffices | `exp11_box.py` | **no** for non-periodic structures: the features scale with the box volume. A 20 → 21 Å box changes them by 15.8 % (B4) |
| Normalized dot with integer ζ is PSD | `exp14_psd.py` | ✓ (min eigenvalue ≥ −5e-14). ζ = 1.5 is **not** PSD even on non-negative VO features (min eigenvalue −1.7e-2), so non-integer ζ fails for a further reason (B10) |
| Block RBF × species kernel PSD | `exp14_psd.py` | ✓ |
| Permutation invariance at 1e-10 | `exp13_permute.py` | holds for fixed hyperparameters. After re-optimization, std changes by 2.1e-10 (A7) |
| Memory: "3.2 GB per copy at U = 2×10⁴" | `exp9_memory.py`, saved-tensor hooks and peak RSS, U = 2000–6000, d = 150 | per copy ✓. A straightforward implementation saves **5.5 copies** for backward and peaks at ~9 copies (B6) |
| `forces_std` cost "about 3N passes" | `exp12_cost.py`, atomic units, N = 8, 16, 32 | 25×, 41×, 92× the cost of `energy_std_gradient`, as expected |
| "as in GAP" (per-atom noise ∝ √N) | not checked: no GAP source available | unverified |

## A. Corrections

**A1. "Its gradient at coincident points is 2(x̃ − x̃′) = 0 … clamped at zero."** The first
derivative is right. The clamp breaks the *second* derivative, which `forces_std` needs now and
milestone 3's force–force covariance needs next. At coincident arguments the expanded
$\lVert\tilde x\rVert^2 + \lVert\tilde x'\rVert^2 - 2\tilde x\cdot\tilde x'$ rounds to a value of
order ±1e-15. `clamp_min(0)` passes no gradient where its input is negative. Wherever that happens
the whole path through $d^2$ is cut, and $\partial^2 k/\partial x\,\partial x' = k/\ell^2$ becomes 0.
Measured in `exp7_clamp.py`:

| Diagonal of the expanded $d^2$ on VO features | < 0 | = 0 | > 0 |
|---|---|---|---|
| atomic, uncentred | 31 % | 34 % | 35 % |
| atomic, centred | 54 % | 18 % | 28 % |
| global, uncentred | 45 % | 22 % | 32 % |

The prior term of \@eq-force-var computed with the clamp differs from the direct-difference kernel
by 56–59 % (atomic), 6–94 % (species) and 100 % (global, centred: the whole prior term is zero).
With a straight-through clamp, `d2 + (d2.clamp_min(0) - d2).detach()`, or with no clamp at all,
it agrees to ≤ 2e-15. Without a clamp, $\exp(+10^{-15})$ is harmless.

Criterion 8 catches this bug only when the rounding happens to fall below zero. In one of my six
cases (global, uncentred) it did not. Fix:
- the clamp must not block the gradient, so drop it or make it straight-through, and say why in
  the post;
- add a deterministic test: the kernel's mixed Hessian at coincident points against the
  direct-difference formula.

**A2. "It is agox-chg's `uncertainty_forces`."** It is the negative of it.
- agox-chg's CHGNet path returns $-\partial\sigma/\partial\mathbf r$
  (`modules/chg/delta_chg_inherit.py:181-185`: `-1 * grad(delta_std.sum(), positions)`).
- agox's own GPR returns $(1/\sigma)\,\partial k^\top K^{-1}k = -\partial\sigma/\partial\mathbf r$
  (agox `models/GPR/GPR.py:257-261`).
- agox's LCB uses `F - kappa * sigma_force` (agox `acquisitors/LCB.py:73`). With agox's sign that
  equals the post's $\mathbf F + \kappa\,\partial\sigma_E/\partial\mathbf r$.
- agox-chg's `models/standalone_model.py:60` returns $+\partial\sigma/\partial\mathbf r$, so
  agox-chg is inconsistent with itself.

The post's LCB formula is right and its name is right. Fix the sentence: "agox's and agox-chg's
`uncertainty_forces` is $-\partial\sigma_E/\partial\mathbf r$", and record it in the deviations
table. Any adapter in agox must negate it.

**A3. \@eq-transform in float64 and criterion 9.** "θ stays strictly inside its bounds, and the
gradient with respect to u is never exactly zero" holds in exact arithmetic only. `sigmoid(u)`
rounds to 1 for u ≥ 37 (`exp4_transform.py`):
- θ overshoots: with [0.01, 100], u = 37 gives θ = 100.00000000000013 > hi, and dθ/du = 0
  exactly for every u ≥ 37;
- at the lower end θ is in range but can equal lo: with [0.1182, 1182], u = −40 gives θ = lo;
  with [1.2e-7, 0.012] it lands one ulp below lo.

Criterion 9 ("inside for u ∈ [−50, 50]", "∂θ/∂u > 0 for finite u") therefore fails as written. Fix
either the claim or the formula:
- evaluate $\log\theta = \log\theta_\text{hi} - \Delta\,\sigma(-u)$ for $u > 0$ (and the stated
  form for $u \le 0$), so that the derivative stays non-zero up to |u| ≈ 700;
- clamp the *value* to $[\theta_\text{lo}, \theta_\text{hi}]$ to absorb the last-ulp overshoot of
  `exp(log hi)`;
- test strict monotonicity on |u| ≤ 30 and closed bounds on [−50, 50].

The round trip is fine (≤ 3.1e-15; the 1e-12 tolerance has a 300× margin).

**A4. "At a bound, u grows without limit and the run ends at `max_iter`."** Not observed. The
gradient decays like $e^{-u}$, so torch's L-BFGS stops on `tolerance_change` within a few dozen
iterations (`exp5_bounds_restarts.py`). With ℓ's optimum above its bound it took 37 iterations,
ending at u = 22 and θ within 1.4e-9 of the bound in log θ. With `tolerance_change = 0` it took
42 iterations, ending at u = 25. That is a good outcome, but the report must not call it
"converged". It is a bound hit, which the 1e-3-in-log-θ rule detects. Correct the text, and have
the report show both the stopping reason and the bound flag (B5).

**A5. "L-BFGS … reaches an interior optimum to a gradient tolerance, which the comparison with
scikit-learn needs."** With `tolerance_grad = 1e-7` on LML/n, torch's L-BFGS stopped on its
default `tolerance_change = 1e-9` at max|g| = 8.1e-6 (`exp3_lbfgs_stop.py`, n = 40). With
`tolerance_change` = 1e-12 or 0 it stalled at 2.3e-7: the strong-Wolfe search cannot make further
progress at κ(K) ~ 1e6. The gradient tolerance is not reachable, and the comparison with
scikit-learn does not need it: the hyperparameters agree to 2.7e-6 – 1e-5 anyway. Fix:
- specify `tolerance_change` in `OptimizationSettings`;
- define "converged" as either criterion met;
- drop the claim.

**A6. Criterion 2 as written fails on rounding.**
- "gpmlip's optimum has a log marginal likelihood at least scikit-learn's": torch − sklearn was
  −3.0e-10 (n = 40), −4.2e-10 (n = 100), +7.7e-11 (n = 20) and +1.2e-7 (n = 200). Both sit on
  the same optimum within rounding. Use ≥ sklearn − 1e-8·max(1, |LML|).
- "Every comparison asserts … κ(K) ≤ 10⁶" cannot hold at an optimum the test does not choose.
  κ(K) at the optimum is 8.8e5 (n = 20), 3.7e7 (n = 100) and 2e8 (n = 200). The global LJ optimum
  also drifts towards the upper bounds of ℓ and a as n grows: the log distance is 1.9 at n = 20,
  0.9 at n = 100 and 0.37 at n = 200, because ℓ and a trade off along a ridge. Use n = 20, assert
  κ ≤ 1e6 and the 0.1 margin from the bounds there, or state a separate κ bound for criterion 2.
- "Within 1e-6 relative" is ill-posed when the LML is near zero, and it changes sign across the
  data sets I tried. Use an absolute tolerance scaled by n, for example 1e-8·n.

**A7. Criterion 12, "permuting the training structures does not change predictions" (1e-10).**
With the default `optimize=True`, re-optimizing on permuted data moves the hyperparameters by
~1e-9 relative, and `energy_std` by 2.1e-10 relative (`exp13_permute.py`). Above that, with
U > 1000 the "auto" length-scale subset depends on the order. Specify fixed hyperparameters
(`optimize=False`, explicit values) for this criterion.

**A8. The test data have a single N, so criterion 3's "covers … all three noise models" is
vacuous.** Every LJ cluster has 7 atoms and every Cu–Au cell 8. At fixed N the three noise models
coincide up to σ (verified: identical LML). Any bug in which structure's $N_s$ enters $\nu$, such
as a shifted `ptr`, units counted instead of atoms, or an $N$ broadcast from the first structure,
passes every criterion. The same holds for the per-structure weights of species units. Fix: use
cells with different N for species and atomic units in criteria 3, 4, 6 and 8, for example 4-, 8-
and 12-atom fcc cells or cells with a vacancy. Keep fixed N only for global units.

**A9. "n_σ = 8, *or* asserted margins of 10⁻³ Å from every radial and angular kink and from
r_a."** Milestone 1's decision 6, as amended by note 5, requires the r_a margin at *any* n_σ:
n_σ = 8 removes the truncation kinks, not r_a. In my samples the smallest |r − r_a| was
1.3e-2 – 2.3e-2 Å. That is fine, but the test must assert it. Fix the wording to "n_σ = 8 and a
10⁻³ Å margin from r_a".

## B. Gaps and hidden details

**B1. No criterion checks kernel values.** Criteria 3–5 build their references with the kernel
under test, and criterion 1 is isotropic, single-block and global only. A permuted block slice, an
$a_z$ indexed by the wrong species, an ignored ζ, or a `Product` that sums would pass everything.
Add a "kernels" criterion:
- the block RBF equals scikit-learn's `RBF` with the length-scale vector repeated per block (or
  the direct-difference formula), with distinct ℓ per block;
- `SpeciesKernel` equals $\delta_{zz'} a_z a_{z'} k$;
- `NormalizedDot` equals \@eq-dot;
- `Scale`, `Sum` and `Product` equal their definitions;
- each kernel is PSD on test data: min eigenvalue ≥ −1e-12 × max;
- the coincident-point Hessian check of A1.

**B2. Auto length scales for a constant block.** A block that is zero for every training unit has
no non-zero pairwise distances, and the median of an empty set is undefined. Examples are the
blocks of a species in `species` absent from the training data (Au blocks on pure-Cu data), and
any block that is constant across the data. Specify the behaviour: for example ℓ_b = 1, `fixed`,
with a warning, or an error. Add the auto formulas to the criteria, at least that the values equal
the stated median and std ratios. At present a bug there only moves the starting point, and no
test sees it.

**B3. `CompositionMean`: an absent species is one case of a wider problem.** Training compositions
that span less than the composition space leave β undetermined, whether or not every species is
present. If every training structure is Cu₄Au₄, the min-norm β splits ȳ equally, and Cu₅Au₃ is
silently given the same mean as Cu₄Au₄. Generalize the error: raise when a test composition has a
relative residual above 1e-8 after projection onto the row space of the training compositions.
This includes the absent-species case. The text should also say that agox-chg returns β = 0 for an
absent species without an error.

**B4. Global units on non-periodic structures depend on the box.** The global fingerprint scales
with V (milestone 1: $V/N^2$, $\eta V/N^3$). For a cluster, V is the arbitrary box. Changing the
box from 20 to 21 Å scales every feature by exactly 1.1576 = (21/20)³. The feature vector moves by
4.7, against an auto length scale of 11.8 (`exp11_box.py`). Fixed N is not enough. Record the
training cell (or V) for non-periodic structures, and refuse predictions in a different box, or
reject non-periodic structures for global units. The proposed LJ test data are exactly this case.

**B5. Optimization report and failures, precisely.**
- torch's L-BFGS returns no stopping reason. The post must say how "converged" is decided: max|g|
  ≤ `tolerance_grad`, or the loss or step change below `tolerance_change` (A5). The report should
  also flag hyperparameters at a bound (A4).
- When the closure raises inside the line search, torch leaves the parameters at the trial point
  (`torch/optim/lbfgs.py:293-300`: `_set_param(x)` is never reached). A failed start therefore
  leaves the model at a failing point. Because "a later fit starts from them", `fit` must restore
  the parameters of the best start. State that as well.
- Detect failure with `torch.linalg.cholesky_ex` (its `info` output), not by catching exceptions.
  For the record, 0 of 800 draws failed (`exp6_chol_fail.py`), but up to 5 % had κ > 1e12.

**B6. Memory at the stated scale.** "3.2 GB per copy" is right, but a straightforward
implementation keeps several copies:
- 5.5 $U \times U$ float64 tensors are saved for backward;
- peak RSS is ~9 copies: 2.6 GB at U = 6000 (`exp9_memory.py`);
- the copies come from the expanded distance, `exp`, the species mask, the $a_z a_{z'}$ product and
  the weights.

At U = 2×10⁴ that is ~18 GB saved and ~29 GB peak, not a laptop. Either:
- lower the target to ~8×10³ units; or
- specify a lean evaluation:
  - with `SpeciesKernel`, $K_{UU}$ is block-diagonal by species after sorting, so only
    $\sum_A U_A^2$ entries are needed (half for two equal species);
  - fold $a_z$, $w_u$ and the exponent into one fused operation.

Also, energy variances need only the within-structure blocks of $K_{U_*U_*}$. Form them per
structure, not as a $U_* \times U_*$ matrix for the whole test batch.

**B7. `forces_std` non-negativity.** The post clamps `energy_std` but not `forces_std`. Say
$\sqrt{\max(\cdot, 0)}$. Criterion 8's "it is non-negative" then holds by construction, so test the
*unclamped* variance ≥ −1e-10 × the prior force variance instead. Also assert that the second term
is at least 10 % of the first, so the comparison exercises the posterior and not only the prior.
I measured 27–90 % on my cases; far from the data it can be ~0.

**B8. Criterion 9's LML gradient test has no tolerance.** Measured (`exp15_lml_grad.py`): with
h = 1e-4 the relative error is 2.1e-8 at a point away from the optimum. Near the optimum it is
7.5e-6, because the gradient itself is small. Specify: test at the auto starting point, h = 1e-4,
tolerance 1e-6 × max|g|.

**B9. Finite-difference tolerances: units, and "away from training data".** The measured worst
ratios of error to tolerance (`exp8_fd.py`) are below. All pass, so the tolerances stand.

| Quantity | Away from training | Near training (one atom moved by 0.02 Å) |
|---|---|---|
| forces | 7.6e-4 | 6.4e-3 |
| stress | 1.8e-2 | 9.7e-2 |
| `energy_std_gradient` | 5.7e-3 | **0.48** |
| force variance | 1.8e-2 | 0.13 |

- The absolute term "10⁻⁹ eV/Å" is in the wrong units for stress (eV/Å³). Give the units per
  quantity.
- Quantify "away from training data": for example, assert $\sigma_E \ge 0.1$ × the prior
  standard deviation. Near training data the std-gradient margin is only 2×.
- Criterion 8 needs only *two* displaced copies, $r \pm h\,e_{ic}$: their 2×2 posterior covariance
  holds all four κ entries. "Four displaced copies" reads as if four were needed.

**B10. The deviations table is incomplete.** Missing rows:
- agox-chg's `Dot` kernel has its exponent as a continuous hyperparameter in (0, 5) with no
  transform (`kernels/dot.py:7-27`). A non-integer entrywise power is not PSD even for
  non-negative features: ζ = 1.5 on VO features gives min eigenvalue −1.7e-2 (`exp14_psd.py`).
  This strengthens the post's reason for integer ζ.
- agox-chg's predicted variance includes the unit-level noise (`noise.py:12`; `X1 is X2` at
  prediction).
- agox-chg's "atomic" mode uses the `sparse-additive` strategy (`model_builder.py:47`). Its
  variance is identically zero (`sparse_additive_strategy.py:80`) and its hyperparameters are not
  optimized (`model_builder.py:65-66`). The post's critique of the atomic energy variance applies
  to the additive strategy, not to what agox-chg actually runs for atomic units. Say so.
- `StandardScaler` and `normalize_y` exist in agox-chg but are off by default.

**B11. Small items.**
- `mean.fit(train)` should see only structures with `has_energy`.
- The calculator should not report stress for non-periodic structures (ASE convention), even when
  they have a box.
- The GAP claim ("as in GAP") is unverified here; cite a source.

## C. Choices that are cheap now and costly later

**C1. Make the energy cross-covariance the posterior's primitive.** Define
`energy_cross_covariance(batch, pos1, cell1, pos2, cell2) -> (n_graphs, n_graphs)` on every
posterior. Derive from it, generically:
- `energy_std` (the diagonal at pos1 = pos2);
- `energy_covariance`;
- `energy_std_gradient`;
- `forces_std`, as the mixed derivative with two leaves, which covers *both* terms of
  \@eq-force-var at once.

`exp16_generic_forcevar.py` shows that this equals prior − ‖J_v‖² to 1.3e-15, with 3N passes in
total instead of 3N plus min(n, 3N). \@eq-force-var as written is exact-GP-specific: it needs $L$
and $\mathbf v$. With the generic form, projected-process (M4), SVGP (M6) and ensembles (M8) get
`forces_std` for free. Milestone 3's force–force covariance is the same two-leaf mixed derivative
of the *prior* cross-covariance.

**C2. Separate inference from the model.** `GPModel.log_marginal_likelihood` and
`GPModel.fit -> ExactPosterior` make exact inference a method of the prior. Milestone 4 has a
different objective with streamed accumulation, milestone 6 an ELBO with variational parameters.
Either would have to override or bypass `GPModel.fit`. Keep `GPModel` as the prior: featurizer,
units, kernel, mean, noise and `hyperparameters()`. Put objective, optimization and conditioning
in an inference object: `ExactInference(settings).fit(model, train) -> ExactPosterior`, and later
`ProjectedProcess(inducing).fit(...)`. Changing this after milestone 2 means changing a public
signature.

**C3. What the posterior copies.** A deep copy of the whole model is cheap with Valle–Oganov. With
milestone 5's pretrained GNN featurizers, which are large and frozen, an agox-style loop that
refits every iteration would copy the network each time. Copy the hyperparameter-bearing modules
(kernel, mean, noise) and hold the featurizer by reference while it has no trainable parameters.
Also, "its parameters are exactly the raw hyperparameters" stops being true at milestone 7. Have
the optimizer iterate an explicit `model.hyperparameters()`, not `model.parameters()`.

**C4. A mean's covariance as a low-rank basis.** `covariance(batch_a, batch_b) -> (n_a, n_b)` is
dense and cannot be streamed. Every planned case is low rank: $c = \Phi B \Phi^\top$, with Φ the
composition vectors for reference energies, or the constant 1 for criterion 5. Specify
`basis(batch) -> (n, p)` and `basis_covariance() -> (p, p)`. The exact GP builds $C$ from them.
Projected process and SVGP treat them as $p$ extra features with a Gaussian prior, which streams.

**C5. Noise per observation type.** Milestone 3 adds force and stress noise. Make the noise
object keyed by observation now: `Noise(energy=PerAtom(σ_E))`, with `forces=…` and `stress=…`
added later. Otherwise `Noise(model=...)` changes signature in milestone 3.

**C6. Per-atom 3×3 force covariance instead of per-component variances.** Each backward pass of
the mixed derivative already returns a whole row
$\partial^2\kappa/\partial r_{ic}\,\partial r'_{jd}$ for all $j, d$. The per-atom 3×3 blocks, or
the full $3N \times 3N$ force covariance, cost nothing extra. Per-component variances are
frame-dependent: they do not rotate as a vector. The per-atom 3×3 block rotates as $R\Sigma
R^\top$. Either return the blocks, as `forces_covariance` with shape (n_atoms, 3, 3), with
`forces_std` as the square root of their diagonal, or state the frame dependence. Criterion 12
could then include them.

**C7. Where the fixed-N rule lives.** "Global units require one N" is a property of the
Valle–Oganov global fingerprint, not of global units. Mean-pooled GNN features (milestone 5) have
no such restriction. Put the requirement on the featurizer, as a flag on `GlobalFeaturizer`, for
example `size_dependent: bool`. The fixed-volume requirement for non-periodic structures (B4)
belongs there too.

**C8. The RBF centring vector as fit-time state.** For VO features it makes no measurable
difference: uncentred errors are ≤ 3e-12 against a 1e-8 tolerance, and |x̃|² ≈ 0.5–0.8 in
length-scale units (`exp2_sklearn.py`, `exp7_clamp.py`). Yet it adds state to the kernel, to the
posterior, and to every composite kernel, and it needs a pass over the data before streaming
(milestone 4) or after every feature update (milestone 7). Make it an optional fixed
constructor argument, defaulting to none. GNN embeddings with a large common offset can set it
explicitly.

**C9. Posterior coefficients that extend to milestones 3 and 4.** $\boldsymbol\beta_U$ over
training units covers energy observations only. With force observations (milestone 3) the mean
gains $\sum_u \nabla_{x_u} k(x_*, x_u)\cdot \mathbf b_u$. With inducing points (milestone 4) the
support set is the inducing units. Name the stored pieces generically now, as "support units" plus
coefficients, so that the prediction code is shared.

## D. Open questions

**D1 (post's OQ1, noise in `energy_std`).** Keep the latent std as the default. Add a
`noise_variance(batch)` method on the posterior, so that the calibration plot in the validation
document does not reimplement $\nu(N)$. Note in the post that agox-chg's reported variance does
include its unit noise (B10).

**D2 (OQ2, OLS or WLS).** Keep OLS, as agox-chg does. The residuals' covariance is dominated by
the GP prior, not by $\sigma^2\nu(N)$, so 1/N weights are not "consistent" either. The principled
fix is the Gaussian prior over reference energies (C4), which estimates β jointly with the GP.

**D3 (OQ3, absent species).** Keep the error, and generalize it to compositions outside the
training row space (B3). For agox's fixed-stoichiometry searches it never fires. When it does
fire, the alternative would be a silently arbitrary mean.

**D4 (OQ4, auto heuristics).** As starting points they work: every optimum except the noise was
interior, and the first start found the best optimum in the LJ restarts. But they are biased.
- Global LJ: ℓ and a came out 19× the auto value, σ 7.7×.
- Cu–Au: a came out 4.5–37×, and 2 of 5 block length scales sat at the 100× upper bound.

Irrelevant blocks switching off is legitimate ARD (D9). The validation document should show these
ratios, as the post plans.

**D5 (OQ5, persistence).** Defer, but make it possible now. The posterior should be reconstructible
from the model configuration, the raw hyperparameters and the training batch: re-conditioning is
deterministic and cheap at this scale. Do not rely on pickling modules.

**D6 (OQ6, zero-norm unit).** Keep the error. Defining k(0, ·) makes the kernel discontinuous at 0
and its derivative undefined. An isolated atom is better served by the RBF, under which all such
units coincide at x = 0. `NormalizedDot` is not in the typical-kernel table anyway.

**D7. "auto" resolved once, at the first fit.** In agox-style active learning the first fit sees
a handful of structures. Bounds derived from them, at ±100×, then stay fixed as the data grow,
while the optimum moves: in the global LJ case it moves towards the upper bound as n grows (A6).
Decide whether "auto" bounds are re-derived at each fit, with the initial values carried over, or
frozen as the post says. If frozen, the report's bound flag is the safeguard. Say so.

**D8. The noise lower bound acts as a jitter.** With noise-free reference data (LJ, EMT, tightly
converged DFT) σ goes to its lower bound $10^{-3}\sigma_\text{auto}$. Cu–Au reached it within
2.6e-3 (species) and 9e-2 (atomic) in log, with κ(K) ≈ 6.7e7. The bound then sets the
conditioning and the effective regularization of every validation fit. That is acceptable, but it
should be a stated choice ("the noise lower bound is the regularization floor"), not a side
effect.

**D9. Upper bound of block length scales.** 100× the median distance was hit by 2 of 5 blocks in
both the species and atomic Cu–Au fits. A block at its upper bound is effectively switched off, so
this is harmless for predictions. But it makes the report flag a "bound hit" on every fit.
Consider $10^3\times$ for length scales, or exempt length-scale upper bounds from the warning.
