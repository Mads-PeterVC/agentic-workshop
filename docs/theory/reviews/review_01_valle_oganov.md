# Review — `docs/theory/01_valle_oganov.qmd` (Milestone 1, Valle–Oganov fingerprints)

I reviewed the theory post before implementation. agox was **not run**: installing it was not
permitted in this session. Instead I transcribed agox's Cython `get_feature` and the radial part
of `get_featureGradient` line by line into Python (`agox_np.py`, with switches that repair each
suspected bug). I also wrote an independent torch implementation of the post's equations on top of
milestone 0's `build_edges` (`vo.py`). The agox source is the clone at commit 49582a6,
`agox/models/descriptors/`. Line numbers below refer to
`fingerprint_cython/angular_fingerprintFeature_cy.pyx` ("pyx") unless stated. The environment was
torch 2.15.0, ase 3.30.0 and matscipy 1.3.1, in float64. Scripts are in the reviewer's scratch
directory (`review01/`): `vo.py`, `agox_np.py`, `exp1_global.py` … `exp15_jax_sign.py`.

**The construction is right.** \@eq-global with the [A≠B] term, the 4πr²Δ·N²/V and
`smearing_norm` normalizations, the unordered-neighbour loop, f_c, η and N³/V all reproduce the
transcription of agox's loops to ≤ 2.6e-15 relative. Once the reflection is repaired, this holds on
five structures, including three species in a triclinic cell where triplets contain self-images.
Both suspected agox bugs are confirmed by the transcription. The third suspect, `binwidth1` in the
angular `center_bin`, is harmless. The radial gradient of agox is not the derivative of its own
features.

Four problems must be fixed before tests are written:
- radial continuity fails when $r_\text{r}$ is not a multiple of Δ (A1);
- the mass identity needs $n_\sigma\sigma_\theta \le \pi$ (A2);
- criterion 1's angle restriction excludes every common dense crystal (A3);
- criterion 6 as written either tests nothing or sits on truncation kinks (A5).

The atomic layout cannot scale to MPtrj's 89 elements (C1). Decide that before milestone 2.

## 0. What was verified

| Claim in the post | How checked | Result |
|---|---|---|
| \@eq-global matches agox's Cython loops term by term | `exp1_global.py`, `exp11_three_species.py`: post's eq-global (via atomic features, `vo.py`) vs transcription, 5 structures: NaCl (rattled, 2 species), Pt₆Au₄ cluster in a box, Cu fcc slab, SrTiO₃ in a triclinic cell (3 species, self-images), skewed Si₂ | agrees to ≤ 2.6e-15 relative (radial and angular) once agox's reflection is repaired. Ordered pairs with images, `Rij > Rc1+nσσ` / `< 1e-6` (pyx:285), the sorted species pair (pyx:289-295), `0.5·erf/smearing_norm1/(4πr²Δ N²/V)` (pyx:298-319), unordered neighbour pairs (pyx:362-372), f_c·f_c, N³/V, η at the end (pyx:426): all as the post says |
| Unordered-neighbour loop counts each pair once | reading pyx:355-372: `cell_index2 ≥ cell_index1`, `k_start = j+1` in the same cell | yes: these are exactly the pairs p<q of the neighbour list in (cell, atom) order, including two images of one atom and images of the centre itself |
| `N_r = ceil(r_r/Δ)` | `exp4_radial_cutoff.py` + float scan | `6/0.2` → 30 exactly. But `2.1/0.3` → 8 bins (last bin [2.1, 2.4)), and 37 of 614 (r_r = kΔ ≤ 12 Å, Δ ∈ {0.05,…,0.7}) pairs give one extra bin. See A1 |
| Deviation 3: reflection at θ=0 off by one | reading pyx:406-407; transcription vs post's eq with an "agox reflection" variant | **confirmed**: bin b≥1 receives the mass of [−bΔ_θ, −(b−1)Δ_θ); bin 0 receives none from below. The transcription equals this formula to 1e-15 on all structures. At θ=0, L1 misplacement is 0.40 of the unit mass; w̃ is not even, dw̃/dθ(0⁺) up to 0.33 rad⁻¹ (`exp3_reflection.py`). At π (pyx:408-409) it is correct |
| `center_bin = floor(angle/binwidth1)` (pyx:395, 665): another bug? | transcription with `binwidth1` ∈ {0.05,…,3.0} with and without the fix (`exp12_binwidth1.py`) | **harmless**: max difference 3.6e-15 on features of size 20. For loop index n the integration interval is [center_bin+n, center_bin+n+1) in angular-bin units *whatever* center_bin is. The n range −⌈m₂−binpos⌉ … ⌈m₂−1+binpos⌉ covers exactly the bins overlapping θ ± n_σσ_θ, and every term is ≥ 0. The gradient code (pyx:665-686) is likewise unaffected |
| Deviation 4: neighbour cells from column norms | reading pyx:720-738; pair counts vs `ase.neighborlist` (`exp2_cells.py`) | **confirmed**. Cell `[[3,0,0],[10,3,0],[0,0,3]]`: agox finds 96 of 212 pairs within 6.8 Å, row norms would find 164, plane spacings 212. Global features off by 62 % (radial). The "+1" (pyx:727) hides it for ASE fcc/hcp primitive cells and mild skews |
| agox's gradient agrees with its features | `exp8_agox_grad.py`: transcribed radial `get_featureGradient` vs central FD (h=1e-6) of transcribed `get_feature` | **no**: 5.1e-4 relative. The mismatch disappears (1.2e-9) when the Gaussian-density terms of *clipped* edges are removed (`exp8b_fixed_grad.py`). See B2 |
| eq-smearing and its normalization | reading pyx:120-122, 316-319 | correct: m₁Δ/σ = n_σ, so `smearing_norm1 = erf(n_σ/√2)` and weight = (erf−erf)/(2 erf(n_σ/√2)) |
| Σ_b w̃_b(θ) = 1 on [0, π] | `exp3_reflection.py`, 20,001 angles | holds to 3.8e-15 if n_σσ_θ ≤ π. **Fails** above: σ_θ=0.8 → 1.1e-5, σ_θ=1 → 8.1e-4, σ_θ=2 → 5.9e-2 (A2) |
| w̃ is even about 0 and π | autograd at 0 and π; w(h) vs w(−h) | correct for the post's formula: derivative ≤ 2.8e-17, w(h)−w(−h) = 0 |
| `dim = S(S N_r + ½S(S+1)N_θ)` | `vo.py` layout | correct |
| Global = linear map of Σᵢ aᵢ | `vo.global_from_atomic` vs transcription | correct, including the [A≠B] term and η/η_a |
| Supercell: atomic unchanged, radial F intensive, angular G ∝ 1/n | `exp9_size_scale.py`, NaCl rattled vs 2×1×1 | atomic 8.5e-16; F ratio 1 ± 9e-15; G ratio 0.5 ± 7e-14 |
| f_c(r_a) = f_c′(r_a) = 0 for γ ≥ 1 | algebra; pyx:64-80 | true for any γ > 0. f_c″(r_a) = γ(γ+1)/r_a² ≠ 0, so the angular part is C¹, not C², at r_a (B11) |
| Radial part enters at r_r + n_σσ_r with zero weight | `exp4_radial_cutoff.py` | true only if N_rΔ = r_r. Otherwise a jump of 2.0e-4 of the pair's mass (A1) |
| Truncation kink e^{−n_σ²/2} = 3.4e-4 of the peak | algebra; agox gradient mismatch 5.1e-4 relative (exp8) | correct. With defaults n_σσ_r = 4Δ, so kinks sit at every multiple of 0.2 Å (B1) |
| Collinear: exact derivative is 0; clamp gives finite, correct gradients | `exp5_derivs.py`, `exp6_collinear.py`, `exp7_exactcos.py` | first derivatives: correct (FD agreement 3e-11 on fcc and a chain with exact |cos| = 1). Clamp zeroes the gradient for transverse offsets < √(2δ)·r ≈ 9e-8 Å; error there ≤ 1.5e-7 per Å per unit bin weight. **Second derivatives** at collinearity are 0 instead of −2.44 Å⁻² (C3) |
| Tolerances: agox 1e-12, invariance 1e-12, normalization 1e-13 | measured | margins ≥ 400× (B1 for FD) |
| FD: h=1e-5, tol 1e-6·max/σ_r | `exp5_derivs.py` | positions 8e-11 (ratio 1.6e-4 of tol); global strain 5e-8 (3e-3); atomic strain 4.6e-9 (9e-3). h=1e-3 fails (8.8×). On kinks it fails: fcc a=3.60 strain 6.4×, chain of 2.0 Å 67× (A5, B1) |
| Batching exact on CPU | `exp14_batch_exact.py`: `index_add_`, `index_put_(accumulate)`, `scatter_add_`, 20 graphs × 9,600 rows, 5 threads | bitwise equal |
| Deviation 5 (JAX variant) | reading `fingerprint_jax/utils.py:69, 198, 203, 269, 273` | correct as stated. Also: the JAX displacement `R[i]−R[j]+S·C` (utils.py:195, 257) has the wrong sign for matscipy's `ijS`: 152 of 256 image distances in NaCl are wrong (`exp15_jax_sign.py`). One more reason not to use it |

## A. Corrections

**A1. "A pair enters the radial features at r = r_r + n_σσ_r with zero weight … The features are
continuous everywhere."** This holds only if the last bin ends at r_r, that is N_rΔ = r_r. Pairs
are cut at r_r + n_σσ_r (pyx:285), but bins run to N_rΔ = ⌈r_r/Δ⌉Δ ≥ r_r. A pair at the cutoff
spreads over [r_r, r_r + 2n_σσ_r], so it still has mass in [r_r, N_rΔ).
- With r_r = 6.1 Å, Δ = 0.2 Å, or r_r = 5 Å, Δ = 0.3 Å, the pair carries 2.0e-4 of its mass
  when it is dropped. That is a jump in every energy (`exp4_radial_cutoff.py`).
- Floating point makes this happen for "round" values too. `ceil(2.1/0.3) = 8`, because 2.1/0.3 =
  7.000000000000001. 37 of the 614 (r_r = kΔ ≤ 12 Å) pairs I scanned behave this way, among them
  (4.2, 0.6) and (1.05, 0.15). agox has the same defect.

The defaults are fine. Fix: require r_r/Δ to be an integer to within 1e-9 relative, set
N_r = round(r_r/Δ), and raise otherwise. Add this to criterion 7.

**A2. "Σ_b w̃_b(θ) = 1 for every θ ∈ [0, π]" (criterion 3) and \@eq-reflection.** One reflection at
each end conserves mass only if the truncated support [θ − n_σσ_θ, θ + n_σσ_θ] lies inside
[−π, 2π] for every θ ∈ [0, π], i.e. **n_σσ_θ ≤ π**.
- Measured: exact (3.8e-15) up to σ_θ = 0.78. Then 1.1e-5 at σ_θ = 0.8, 8.1e-4 at 1.0,
  5.9e-2 at 2.0.
- agox would write out of range in that regime: `abs(newbin)` can exceed N−1, and
  `2N−newbin−1` can go negative (pyx:406-409).

Defaults (0.8 rad) are far inside. Validate n_σσ_θ ≤ π in the constructor, state it under
Parameters, and add it to criteria 3 and 7.

**A3. Criterion 1: "no triplet angle within n_σσ_θ of 0".** As written, this excludes realistic
dense crystals. With r_a = 4 Å and n_σσ_θ = 0.8 rad (45.8°), the angle between the first and
second neighbour shells is below 0.8 rad (`exp3_reflection.py`):

| Structure | Min angle | Triplets below 0.8 rad |
|---|---|---|
| ideal fcc Cu | π/4 = 0.785 | 15.7 % |
| rocksalt NaCl | π/4 = 0.785 | 15.7 % |
| MgO | 0.615 | 14.8 % |
| diamond Si | 0.615 | 10.0 % |

Even a tail crossing 0 breaks the 1e-12 tolerance. For NaCl rattled by 0.05 Å, with minimum angle
0.73 rad, agox and the repaired version differ by 4.6e-7 relative. My random cluster differs by
1.2e-2. Either:
- (a) have the reference script compute and **assert** the minimum triplet angle of every
  reference structure, and pick a low-density crystal that passes; or, better,
- (b) also build a patched agox in the reference environment (one character, `abs(newbin) - 1`
  at pyx:407) and compare dense crystals against it. Store the unpatched output for the same
  structures to document deviation 3 numerically.

**A4. "global features are dimensionless."** F = (V/N²)·ρ is dimensionless, but
G = (ηV/N³)·α has units of Å³: V in Å³, α dimensionless. Correct the statement. D3 bears on it too.

**A5. Criterion 6: "finite, and equals the finite differences, for exactly collinear triplets: a
perfect fcc crystal and a linear chain."** As written, this can pass vacuously or fail for an
unrelated reason (`exp5_derivs.py`, `exp7_exactcos.py`):
- A *primitive* fcc cell has one atom. Its Jacobian with respect to its own position is
  identically zero by translation invariance, and the test compares 0 with 0. Use the cubic cell
  or a supercell.
- Collinearity is "exact" only if cos θ evaluates to exactly ±1. In the cubic fcc cell (a = 3.61)
  only 12 of 36 near-collinear triplets do; the rest sit at 1 − |cos| ≈ 1e-16. The test must
  **assert** that at least one triplet has |cos θ| = 1 in floating point. Otherwise it never
  touches the path it exists for.
- Round geometries sit on truncation kinks (B1): fcc with a = 3.60 (strain FD fails 6.4× over
  tolerance) and a chain with 2.0 Å spacing (positions FD fails 67×). Use a = 3.61 and a chain
  spacing of 1.93 Å. Both pass with ratio ≤ 1.6e-4, and the chain has exact |cos| = 1 at θ = 0
  and π.

## B. Gaps and hidden details

**B1. Where the kinks are, and the FD margin.** Kinks are at r = (bin edge) ± n_σσ_r. With the
defaults, n_σσ_r = 4Δ, so the two families coincide: **every multiple of 0.2 Å is a kink**,
including common lattice distances (3.6, 4.0, 6.0 Å). Angular kinks are at
θ = kπ/N_θ ± n_σσ_θ. State how the test checks the margin: the minimum over pairs of
dist(r, kink set), and over triplets r·dist(θ, kink set). Measured near-kink FD errors are about
half the derivative jump (≈ 3e-5 vs a tolerance of 5e-7), so the margin is not optional.
- Strain FD displaces pairs by h·r ≤ 6.8e-5 Å. Against a 1e-4 Å margin that leaves only 1.5×. Use a
  1e-3 Å margin, or h = 1e-6 for strain.
- The tolerance itself is sound. At h = 1e-5 the measured errors are 1.6e-4 to 9e-3 of it. h = 1e-4
  also passes (1.5e-2), and h = 1e-3 fails (8.8×).

**B2. agox's gradient is not the derivative of agox's features** (pyx:563-564, 686).
- It adds the Gaussian density at *clipped* interval ends, where the true derivative of the
  truncated weight is 0. Radial gradient vs FD: 5.1e-4 relative. Without those terms: 1.2e-9.
- At exact collinearity agox sets dθ/dr = 0 (pyx:644-652). Because of its reflection bug its
  features have a kink at θ = 0, so its forces are discontinuous there.

The post rightly does not port the gradients. Add one sentence: agox's analytic forces are not
consistent with its energies at the 5e-4 level, and gpmlip's autograd forces are not expected to
match `get_featureGradient`.

**B3. Deviation 3, precisely.** Replace "lands one bin too high" with the exact rule. agox's bin
b ≥ 1 receives the mass of [−bΔ_θ, −(b−1)Δ_θ), and bin 0 receives no reflected mass. The total is
conserved, but w̃ is no longer even about 0. At θ = 0, bins 0–4 get
0.20/0.35/0.24/0.13/0.05 instead of 0.40/0.31/0.18/0.08/0.03. This confirms the post by reading
and by transcription. Running agox only rules out a transcription error (D4).

**B4. Deviation 4, precisely.** Two defects:
- column norms instead of row norms (pyx:723);
- vector lengths instead of plane spacings V/|b×c| (pyx:727).

Row norms alone still miss 48 of 212 pairs in the skewed cell. agox also assumes atoms lie within
one cell of the home cell (the "+1"). Reference structures must therefore be **wrapped** as well
as orthorhombic.

**B5. agox freezes the structure at construction.** Volume, pbc, N, the image list and the bond
types are all set in `__init__` (pyx:114-195). `get_feature` ignores the cell of the `atoms` it is
given (pyx:230 is unused), and loops over the template's N (pyx:231-241). The reference script must
build one `Fingerprint.from_atoms(atoms)` per structure (`fingerprint.py:111-126`). Reusing one
descriptor across cells or sizes is silently wrong, or raises an `IndexError`.

**B6. The `binwidth1` in the angular `center_bin` is harmless.** It changes no feature value (see
table). Add a sentence under "Deviations from agox" so that nobody later "fixes" it into a
deviation or hunts for its effect.

**B7. Boundary conventions.** agox includes r = r_r + n_σσ_r and r = r_a (pyx:285, 360, 371: `>`
skips). The post uses `<`. Both contribute zero weight, given A1. Say that the two agree, so a
test author does not chase it.

**B8. What `global_features` differentiates.** V must be |det| of the *passed* (strained) cell,
and N comes from `batch.ptr`. Then stress includes dV/dε. With this, my strain FD of the global
features agrees (ratio 3e-3 of tolerance). State it in the interface section.

**B9. Global block order.** "In species order" is ambiguous. agox's order is:
- radial: pairs (A ≤ B), lexicographic (pyx:142-157);
- angular: centre A, then (B ≤ C) lexicographic (pyx:163-181).

When agox drops blocks, the remaining ones keep this order. Write it out. Criterion 1's block
mapping depends on it.

**B10. Edge cases the tests should name.**
- A single atom (no edges) and a dimer (no triplets): zero features. The empty triplet tensor
  must pass through the scatter.
- A species in `species` that is absent: zero blocks.
- A small cell where triplets contain self-images (verified with SrTiO₃ in a triclinic cell, 3
  species).
- Every lattice with a vector shorter than r_a has the triplet (image +a, image −a) at θ = π.
  Collinear triplets are therefore the *common* case in periodic data, not an edge case.

**B11. γ.** f_c(r_a) = f_c′(r_a) = 0 holds for every γ > 0. γ ≥ 1 additionally keeps f_c′ bounded
as r → 0. Say which reason the post intends. f_c″(r_a) ≠ 0, so the angular part, and with it the
Hessian, is only C¹ at r_a.

**B12. Parameter table.** n_σ is an argument of `Angular_Fingerprint` (pyx:97, default 4), not of
`Fingerprint` (`fingerprint.py:35-62` does not pass it).

**B13. Continuity steps (criterion 5).** The radial change at entry is ≈ 5.8e-6·δ Å⁻³, measurable
at δ = 1e-7. The angular change is quadratic, f_c ∝ (r_a − r)². At δ = 1e-7 that is about 7e-16,
at rounding level. Use steps 1e-2, 1e-3 and 1e-4 Å for the angular cutoff, or compare against an
absolute floor.

## C. Choices costly to change later

**C1. The atomic layout does not scale to MPtrj.** dim = S(S N_r + ½S(S+1)N_θ) (`exp9_size_scale.py`):

| S (species) | Atomic dim | Float64 per atom |
|---|---|---|
| 2 | 300 | 2.4 kB |
| 10 | 19,500 | 0.16 MB |
| 89 (MPtrj) | 10.9 million | 87 MB |

Even without the centre-species padding, an atom has S N_r + ½S(S+1)N_θ = 122,820 components at
S = 89. The roadmap featurizes MPtrj in milestone 4. Decide now between:
- (a) VO is for datasets with few species, and MPtrj uses milestone 5 features; or
- (b) a compact output (`(n_atoms, S N_r + P N_θ)` plus centre species) and a sparse or
  species-embedded variant.

The padding also does not deliver what "never share feature components" suggests. Under a
stationary kernel (RBF), two padded vectors from different species are at distance
√(|a|² + |b|²), not infinitely far, so they still covary. Species independence has to come from
the kernel or the aggregation (milestone 2), and then the padding is pure cost. Recommend
returning the compact block plus the centre species, and letting milestone 2 own species
separation.

**C2. Triplet memory.** At defaults (`exp9_size_scale.py`), edges per atom at 6.8 Å range from 56
(NaCl) to 170 (LiH), and triplets per atom at 4 Å from 91 (bcc) to 325 (MgO).
- Dense (T, 30) evaluation of \@eq-reflection saves 3.3 kB per triplet for backward
  (`exp10_memory.py`): about 1.1 MB per atom for MgO, or 10.8 GB per 10k-atom batch.
- Fine for milestone 1. For milestone 4: evaluate the CDF once at the 3(N_θ + 1) edges (the
  reflected edges are −edges and 2π − edges) and take differences, restrict to the ≤ 17 bins
  within n_σσ_θ, or chunk triplets.

Triplets from sorted edges: filter edges with r < r_a, take counts per centre with `bincount`,
then all pairs within each segment via `repeat_interleave`. Batching keeps the global sort
(milestone 0, B3).

**C3. Second derivatives and the clamp.** The clamp gives correct first derivatives. At exact
collinearity it gives a **zero second derivative**: autograd 0 vs FD −2.44 Å⁻² for bin 29 at θ = π
(`exp6_collinear.py`). The alternatives are worse: atan2(|a×b|, a·b) gives a NaN Hessian there,
and unclamped arccos gives a NaN gradient.
- Milestone 3's force–force covariance J(x)ᵀ ∂²k J(x′) needs only first derivatives of φ, *if* x
  and x′ are separate autograd leaves. If the diagonal blocks reuse one leaf, autograd adds
  ∂²φ/∂x² terms, which are wrong at collinearity and wrong in principle.
- Record this for milestone 3. Note too that torch's clamp backward already returns 0 at exactly
  ±1 (a `where`, verified in 2.15). Keep δ > 0 so the code does not rely on that.

**C4. `global_features` as a method.** quail featurizers will not have it. Make it an optional
protocol (e.g. `GlobalFeaturizer`) that milestone 2's global aggregation requires and type-checks.
Also expose block slices (radial and angular per species pair), so kernels can weight blocks (D1).

## D. Open questions

**D1. η_a.** With η_a = 1, the ratio ‖radial‖/‖angular‖ per atom is 0.35 (Cu), 0.86 (Si),
1.10 (NaCl) and 0.30 (MgO) (`exp13_eta.py`). "Equal norms for a typical environment" is therefore
not one number. And because radial features are in Å⁻³, any such η_a depends on units. In agox's
global fingerprint, the relative weight of angular to radial is η/N (prefactors ηV/N³ vs V/N²),
about 1 for agox's typical η = 20 and N ≈ 20. Recommend:
- η_a = 1 Å⁻³ as a fixed, documented default;
- the featurizer exposes block slices (C4);
- milestone 2 learns per-block scales (separate length-scales) by marginal likelihood instead of
  a hand-tuned η_a.

**D2. Truncation kinks.** Keep the truncated Gaussians with n_σ = 4 as the default, so that agox
is reproduced, and expose n_σ as a parameter.
- n_σ = 8 is the smooth variant without a new formula: the kink falls to e^{−32} = 1.3e-14, below
  rounding. The cost is a cutoff of 7.6 Å (edges × 1.40) and 17 instead of 9 bins touched per pair.
  n_σσ_θ = 1.6 ≤ π, so A2 still holds.
- A separate smooth radial cutoff is not needed: the entry at r_r + n_σσ_r has the same e^{−n_σ²/2}
  derivative jump.
- Force jumps of 3.4e-4 relative are far below DFT force noise. They matter for FD tests (B1) and
  MD energy drift, not for fitting.
- Run the random, hypothesis-style FD tests at n_σ = 8, and the default n_σ = 4 on margin-checked
  structures.

**D3. Size dependence of G.** The question is moot for mixed-size data, for a stronger reason
than the post gives. A global unit has E = ε(x̄) with w = 1, and x̄ = (F, G). F is intensive, so
the predicted energy of an n-fold supercell does not scale with n, whatever normalization G uses.
Global aggregation is meaningful only for fixed N, which is how agox uses it. Recommend:
- keep agox's ηV/N³ (needed for criterion 1);
- state that restriction;
- have milestone 2 reject or warn when global units are fitted across different N;
- add an intensive option, with its own test, only if a use appears.

**D4. Running agox.** Yes, and it is required for criterion 1. Use an environment that does not
enter gpmlip's solve: a separate pixi environment or a throwaway venv, with agox pinned to a
commit. The script in `reference/` should:
- build `Fingerprint.from_atoms` per structure (B5) and wrap positions (B4);
- assert the minimum triplet angle (A3);
- store inputs, parameters, agox version and outputs in one `.npz`.

The same script settles deviations 3 and 4. This review predicts the outcomes:
- a triplet at θ = 0: bin 0 gets 0.20 of its mass instead of 0.40, bin 1 gets 0.35 instead of 0.31;
- the cell `[[3,0,0],[10,3,0],[0,0,3]]`: 96 of 212 pairs.

If agox disagrees with these, the transcription is wrong, not the post. Optionally build the
one-character patch as well (A3b), so dense crystals can be compared to 1e-12.
