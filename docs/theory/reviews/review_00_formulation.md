# Review — `docs/theory/00_formulation.qmd` (Milestone 0, formulation and data model)

I reviewed the theory post before implementation. Library behaviour was checked by experiment
(ase 3.30.0, matscipy 1.3.1, torch 2.15.0, torch-geometric 2.8.1, float64). Scripts are in
the reviewer's scratch directory (`review00/`: `nl.py`, `nl2.py`, `comp.py`, `bnd.py`,
`pyg.py`, `lj.py`, `asecalc.py`). **The physics is right.** Eq. (edge), eq-lj and eq-stress
with ASE's sign all reproduce ASE's `LennardJones` to rounding. Self-images and slabs work.
The singular-cell workaround works, also for a 2D-periodic cell with a zero third vector and
a 1D-periodic cell with two zero vectors. **But the file is broken as a document**
(A1), and three acceptance criteria will fail or flake as written:
- the cutoff boundary differs between matscipy and ASE (A2),
- the relative LJ tolerance is undefined for zero forces (A4),
- the finite-difference tolerance holds only in argon-like units, not reduced units (A5).
The cutoff and label-mask questions should be settled now, because they change the field
table (D1, D2).

## 0. What was verified

| Claim in the post | How checked | Result |
|---|---|---|
| matscipy `ijS` gives $\mathbf d = \mathbf r_j-\mathbf r_i+\mathbf S C$, symmetric $(i,j,\mathbf S)\to(j,i,-\mathbf S)$, no $(i,i,\mathbf 0)$ | experiment: benzene, Cu primitive at $r_c=6$, Pt(111) slab, triclinic, very skewed triclinic | correct; edge sets identical to `ase.neighborlist.neighbor_list` |
| Self-images when a lattice vector is shorter than the cutoff | Cu primitive cell, $r_c=6$ Å: 78 edges, all with $i=j$ | correct |
| Shift components are zero along non-periodic directions | all cases above | correct |
| Positions need not be wrapped | atom moved 7 lattice vectors out (triclinic); slab atoms moved out of the cell along periodic and non-periodic directions | correct: same edge set as ASE, max recomputed $\lvert\mathbf d\rvert < r_c$ |
| Random cells and mixed pbc agree with ASE | 300 random cells, random pbc, fractional coordinates in $[-0.5,1.5)$ | 0 mismatches away from the cutoff boundary; see A2 for the boundary |
| matscipy fails on a singular cell | zero cell, slab with $\mathbf c=0$, wire with two zero vectors | correct: `LinAlgError: Singular matrix` |
| Workaround (complete the non-periodic vectors) gives ASE's edges | molecule, molecule in a 1 Å box with atoms outside, slab with $\mathbf c=0$ and atoms at $z=\pm 30$–$40$ Å, 1D wire | correct for orthonormal, tilted, long and tiny completions; **hangs** for a nearly dependent completion (B1) |
| A periodic direction with a zero vector must be an error | ASE with `pbc=True` and a zero cell | correct, and necessary: ASE does not raise; it returns hundreds of spurious edges. Linearly dependent nonzero periodic vectors make both libraries raise `LinAlgError` |
| `|d_e| < r_cut` for every edge | simple cubic, $a=2$, $r_c=2\sqrt2$ | **wrong for matscipy**, which includes $\lvert\mathbf d\rvert = r_c$ (A2) |
| `Batch.from_data_list`: graph-level `(1,…)` fields stack to `(n_graphs,…)`, bool `pbc (1,3)` stays bool `(n_graphs,3)`, `shifts` concatenated unchanged, `edge_index` offset, `batch` and `ptr` added, empty-edge graph OK | experiment, 3 graphs including one with 0 edges | correct. Also: a Python-float attribute collates to **float32**; any field whose name contains `index` is offset; int32 `edge_index` survives batching as int32 (B2) |
| `num_nodes` without `x` | experiment | inferred from `pos`, no warning |
| `batch[edge_index[0]]` is the graph of an edge | follows from offsetting (verified) | correct |
| Batched edge vectors equal per-graph ones exactly | einsum and bmm, 1/7/300 graphs, CPU | bitwise equal on CPU; not guaranteed on GPU (A6) |
| eq-lj with the $u(r_c)$ shift equals ASE `LennardJones(smooth=False)` | ASE source; torch implementation vs ASE on a cluster, fcc primitive with self-images, compressed triclinic, slab | energy: relative difference ≤ 1.3e-15. Forces: absolute ≤ 2e-13 eV/Å in reduced units. ASE includes $r = r_c$ (`r2 > rc**2` masked) and builds its own `NeighborList` with skin 0.3 |
| ASE forces $\mathbf F_i = -\partial E/\partial\mathbf r_i$ | ASE source; experiment | correct |
| eq-stress $\sigma = V^{-1}\partial E/\partial\varepsilon$ is ASE's sign | derivation: $\partial r_e/\partial\varepsilon_{ab} = d_a d_b/r$, so $\partial E/\partial\varepsilon = \tfrac12\sum_e u'(r_e)\,\mathbf d_e\otimes\mathbf d_e/r_e$; ASE computes $\tfrac1{2V}\sum f_{ij}\otimes d_{ij}$ with $f_{ij}=u'\,\mathbf d/r$. Experiment with a symmetrized full 3×3 strain leaf | correct, $+$ sign; difference ≤ 8e-15 (reduced units) |
| $\mathbf d'_e = \mathbf d_e(I+\varepsilon)$ because $\mathbf S_e$ is an integer | derivation; self-image edges ($\mathbf d=\mathbf S C$) give the right stress in the fcc primitive cell | correct |
| $V=\lvert\det C\rvert$ | left-handed cell: det −1, ASE volume 1 | consistent with ASE |
| FD: $h=10^{-4}$, atol $10^{-6}$, distances > 0.9σ | experiment on 4 structures, two unit systems, $h=10^{-3},10^{-4},10^{-5}$ | holds for argon parameters (force error 4e-9 eV/Å, stress 4e-10 eV/Å³). **Fails** for σ=ε=1 (force 3.3e-5, stress 2.3e-6). Error scales as $h^2$, as the truncation argument predicts (A5) |
| Edges cheap to build | timing: 64-atom Si, $r_c=6$ Å | 0.6 ms, 2944 edges; 2000-atom molecule 0.02 s |
| quail convention `pos[receiver]-pos[sender]+shift_vectors`, sender `edge_index[0]` | read `representation/base.py`, `graph/atoms_graph.py` | correct. quail also stores `cutoff` on the graph and checks it (`core/model.py:127`), see D2 |

## A. Corrections

**A1. The file is corrupted.** Commit 0589b4b inserted the data-model text into the middle of
Formulation item 4. Item 4 ends at "Both are linear" and runs straight into `## Data model`.
The rest of item 4 and all of item 5 (Inference) now appear only as a fragment after the
Tolerances list ("inducing unit features only; …"). That fragment is followed by the old stubs
"## Data model — To be written" and "## Invariants and checks — To be written". The
document therefore has two `## Data model` and two `## Invariants and checks` headings, and
the open questions sit under the stub. Restore items 4–5 from 2f00da5 and delete the stubs.
Check that `pixi run docs` renders, because the anchor `#the-graph-of-one-structure` and the
duplicate headings may clash.

**A2. "An edge is included if $|\mathbf d_e| < r_\text{cut}$" and "This is the convention of
matscipy's and ASE's neighbour lists".** matscipy includes $|\mathbf d| = r_c$ and ASE does
not. Simple cubic with $a=2$ and $r_c=2\sqrt2$: ASE gives 6 edges, matscipy 18. The 12 extra
edges have recomputed $|\mathbf d| - r_c = 0.0$. In 200 lattices rattled by 1e-13 Å with
$r_c$ at a lattice distance, 8 edge sets differed. So:
- Invariant 2 ("every $|\mathbf d_e| < r_\text{cut}$") fails on lattice structures with a
  round-number cutoff.
- Invariant 1 ("equals ASE", exact, "by hypothesis") will flake: hypothesis finds
  boundary cases.

Fix: after matscipy, recompute $\mathbf d_e$ in float64 with the same expression
`edge_vectors` uses and drop edges with $|\mathbf d_e| \ge r_c$. The strict inequality then
holds by construction. Compare with ASE only on pairs with $\bigl||\mathbf d|-r_c\bigr| >
10^{-9}$ Å, and state that margin. ASE's `LennardJones` keeps $r=r_c$ pairs. Their energy is
zero after the shift, but their force $u'(r_c)$ is not, so the LJ test structures need the
same margin.

**A3. "it is not an atom paired with itself in the same cell" / coincident atoms.** matscipy
returns coincident atoms as edges with $d=0$ (verified). The post's check (raise below
1e-8 Å) is therefore needed. Say that the check runs on the recomputed $|\mathbf d_e|$ of
every edge, self-images included. Then a lattice vector shorter than 1e-8 Å is also caught
by the same check.

**A4. "Lennard-Jones against ASE: relative 1e-12; … differ only in summation order".**
- Relative tolerance per component is undefined where the reference is zero. Forces in the
  symmetric fcc primitive cell are about 1e-18 in both codes, so the relative difference is
  1.0.
- Off-diagonal stress of cubic structures is exactly zero, so the same problem applies.
- Near-equilibrium components cancel large pair forces. The measured worst relative
  component was 3.7e-13, too close to 1e-12 for a hypothesis test.
- The two codes also differ in formula, not only summation order: ASE uses
  `(sigma**2/r2)**3`, and a torch version would use `norm` and then a power.

Use `atol` scaled to the problem, for example `rtol=1e-12` plus
`atol=1e-12·Σ_e|u'(r_e)|` for forces, and the analogue for stress.

**A5. Finite-difference tolerance.** The truncation argument is right. Measured errors scale
as $h^2$: 3.6e-7, 3.6e-9 and 4.1e-11 eV/Å at $h=10^{-3},10^{-4},10^{-5}$. Rounding is not yet
visible at $h=10^{-5}$. But an absolute 1e-6 is a statement about units, because the error is
$\approx h^2\sum|u'''|/6 \propto h^2\epsilon/\sigma^3$ for both forces and stress.

| LJ parameters | max FD force error ($h=10^{-4}$) | max FD stress error |
|---|---|---|
| σ = 3.4 Å, ε = 0.0104 eV (argon), $d_\min$ ≥ 0.91σ | 3.9e-9 eV/Å | 3.5e-10 eV/Å³ |
| σ = 1, ε = 1 (ASE defaults), $d_\min$ ≥ 0.91σ | 3.3e-5 | 2.3e-6 |

The post must fix the test parameters (argon-like) or scale the tolerance by $\epsilon/\sigma$
($\epsilon/\sigma^3$ for stress). With argon parameters, 1e-6 has a margin of about 250 for
forces and 3000 for stress. Also state:
- **FD runs on the fixed graph.** A pair within $h$ (or $h\,r_c$ in strain) of $r_c$ crosses
  the force discontinuity of `smooth=False`. That gives an error of order
  $|u'(r_c)| \approx 0.011\,\epsilon/\sigma$, far above 1e-6.
- **Strain steps displace pairs by up to $h\,r_c$.** That is 1e-3 Å for argon at
  $r_c=3\sigma$, ten times the position step. This is why the stress error is not smaller
  relative to its scale.

**A6. "Batched against single-graph edge vectors: exact; the arithmetic per edge is the
same."** True on CPU (bitwise, verified for einsum and bmm). Batched GPU matmul kernels may
order or fuse differently. Either say "exact on CPU" or use 1e-15 relative.

**A7. "Geometric invariance: 1e-12 Å, rounding in the rotation."** The rounding is relative
to $|\mathbf r|$, and positions are explicitly unwrapped, so they can be large. Use
`1e-14·max|r|` or similar. "Rebuilding the edges" after a lattice translation changes the
$\mathbf S_e$ and the order of edges, and near the boundary also the set (A2). Compare sorted
per-pair lengths with the A2 margin, not edge lists.

**A8. Invariant 7 asks for stress of a molecule.** ASE raises `PropertyNotImplementedError`
for stress when `cell.rank < 3` (verified for the zero-cell cluster). A slab with a zero
$\mathbf c$ also has $V=0$. Stress is defined only for a rank-3 cell. For a slab with vacuum
it is divided by the volume including the vacuum, as in ASE. Say so in eq-stress and in
invariant 7.

**A9. Roadmap disagrees with the post.** The decision table and milestone-0 validation in
`roadmap.qmd` say the data model stores `shift_vectors`. The post stores integer `shifts`.
Update the roadmap in the same change. (`pyproject.toml` also still says "built on
gpytorch", against the roadmap's GP-layer decision.)

## B. Hidden details

**B1. The singular-cell completion must be well-conditioned.** The post says only "vectors
that complete the periodic ones". Every completion I tried gave ASE's edges: unit
orthonormal, tilted `[5,3,100]`, 1e-3 Å long. But a completion nearly parallel to a periodic
vector (`a + 1e-9 ẑ`) makes matscipy **run for over 90 s** on a 12-atom slab. Specify the
completion as orthonormal vectors orthogonal to the periodic ones (Gram–Schmidt), with
length ≥ 1 Å. Define "singular" by a condition number or a relative-determinant threshold,
not `det == 0`. Reject ill-conditioned periodic cells up front.

**B2. dtypes from matscipy and torch-geometric.**
- matscipy returns `i`, `j`, `S` as **int32**. They must be cast to int64 explicitly; an int32
  `edge_index` survives batching unchanged.
- `shifts` (int64) cannot be multiplied by a float64 cell (`RuntimeError: expected scalar
  type Long`), so `edge_vectors` casts them with `shifts.to(pos.dtype)`.
- A Python float stored on a `Data` (for example a cutoff) collates to a **float32** tensor,
  which would break invariant 6. Every scalar is stored as a float64 tensor of shape `(1,)`.
- Any future field whose name contains `index` (for example a unit index in milestone 2) is
  offset by `num_nodes` when batched. Name such fields deliberately, or override `__inc__`.

**B3. Edge order.** matscipy and ASE return edges sorted by `edge_index[0]`, and batching
keeps the order because offsets increase. Milestone 1 needs this for angular terms: triplets
are built from a CSR pointer over the edges of each centre. State the sorted order as an
invariant and test it.

**B4. Direction and naming of an edge.** The post calls `edge_index[0]` "centre". In quail and
in torch-geometric's default `source_to_target` flow, `edge_index[0]` is the *sender*, and
messages are aggregated onto `edge_index[1]`. The vector formula is the same in both, so
nothing breaks, but the aggregation index differs. Odd-parity angular terms
(odd $l$ spherical harmonics) change sign with the vector's direction relative to the
aggregating atom. Say which index featurizers scatter onto, and use quail's words
(sender/receiver) to avoid a sign bug in milestone 5.

**B5. Which labels from the calculator, and how.**
- `atoms.calc.results` keeps stale values after the atoms move. Verified: after moving an
  atom, `results` still has `energy` and `forces`, while `get_potential_energy()` raises.
  Use `atoms.calc.get_property(name, atoms, allow_calculation=False)`, which returns `None`
  when stale or absent.
- Raw results are the *unconstrained* forces. `atoms.get_forces()` zeroes `FixAtoms` atoms.
  Say which one is intended. It matters for agox surface data, where the template atoms are
  fixed.
- Say whether `energy` or `free_energy` is the label. For smeared DFT, the forces are
  derivatives of the free energy.

**B6. Strain parameterization.** Differentiate with respect to a full 3×3 leaf that is
symmetrized before use, or an unsymmetrized one; for an invariant energy the two agree.
Never use 6 independent components, which double the off-diagonal entries. Batched stress
uses one strain per graph, shape `(n_graphs,3,3)`, applied as `pos @ (I+ε)[batch]`.

**B7. Edges beyond a consumer's cutoff.** eq-lj sums over all edges with $u(r)-u(r_c)$. On a
graph built with a larger cutoff, this silently adds wrong pair terms. `lennard_jones` and
every featurizer must mask $|\mathbf d_e| < r_c$ themselves (see D2).

**B8. `to_atoms` scope.** It drops labels, tags, constraints, magnetic moments and `info`.
Say so, or attach a `SinglePointCalculator` with the labels.

## C. Engineering

**C1. Add stress labels to the table now.** Reserve `stress (1,3,3)` float64 and
`has_stress (1,)` bool, zero and False when missing. MPtrj ships stress. Adding fields later
touches every loader, cache and test fixture, while reserving them costs 72 bytes per
structure. Note that VASP and MPtrj stress is in kBar with the opposite sign to ASE (ASE's
VASP reader multiplies by −0.1 GPa). The conversion belongs in milestone 4 ingestion, not
the model.

**C2. Energy label shape.** quail uses `energy` of shape `(1,1)`, batched to `(n_graphs,1)`.
gpmlip uses `(1,)`. Either is fine, but the adapter (milestone 5) must reshape, and the post
says the conventions match quail's. List every difference from quail in one place: `numbers`
vs `x`, `shifts` vs `shift_vectors`, energy shape, `pbc` tensor vs numpy (quail's numpy
`pbc` batches to a Python list), no `requires_grad` on `pos`, and cutoff (D2).

**C3. Scale argument.** Graph construction is cheap: 0.6 ms for 64-atom Si at 6 Å, so a
1.5M-structure pass is minutes per core. That supports building graphs in workers. Two costs
the post does not name:
- Graphs carry int64 indices and shifts, 40 bytes per edge, about 2 kB per atom at 6 Å. If
  graphs are ever cached to disk, use int32 indices and int8 shifts, and cast on load.
- The per-worker cost will be the featurizer and its Jacobian, not the edges. Milestone 4
  needs per-observation derivatives of features with respect to positions. Keep
  `edge_vectors` as the only geometric input so that featurizers can expose
  $\partial x_i/\partial\mathbf d_e$ per edge (local, `(n_edges, d, 3)`) and scatter it to
  atoms, instead of full autograd Jacobians.

**C4. Construction function signature.** Make construction `from_atoms(atoms, cutoff)` and a
pure function `build_edges(pos, cell, pbc, cutoff) -> (edge_index, shifts)` that works on
numpy arrays. Data-loader workers and the quail adapter then share it. This also gives one
place for the completion (B1), the boundary filter (A2) and the coincidence check (A3).

## D. Open questions

**D1. Per-structure or per-atom force masks.** Recommend **per atom**: `force_mask
(n_atoms,)` bool. Keep `has_energy (1,)` (and `has_stress (1,)`) per structure.
- It has the shape of `forces`, so every likelihood indexes with it directly, with no
  `has_forces[batch]` broadcast.
- It covers fixed or buffer atoms (agox templates, B5) and cluster-cut training data.
- A per-structure mask is `scatter_min(force_mask, batch)`, so nothing is lost.
- Switching from per-structure to per-atom later changes every loss and accumulation path
  in milestones 3, 4 and 6. Making it per atom now costs one byte per atom.

**D2. How a consumer guarantees its cutoff.** "Build graphs through the consumer" will not
hold in milestone 4: dataset workers and on-disk caches build graphs, not the featurizer. It
does not hold in milestone 5 either, where quail models read and check `graph.cutoff`
themselves. Recommend:
1. Store `cutoff` on the graph as float64 `(1,)` (float32 otherwise, B2).
2. Every consumer asserts `batch.cutoff >= self.cutoff` for all graphs, as quail's
   `_check_cutoff` does.
3. Every consumer masks $|\mathbf d_e| < r_c$ itself (B7). A larger graph cutoff then costs
   only time, and a smaller one is caught.

This also serves the Valle–Oganov angular part, which uses a smaller angular cutoff on the
same graph. The "cannot be detected" cost the post accepts then disappears.

**D3. `numbers` vs `x`.** Keep `numbers`.
- In torch-geometric, `x` means the float node-feature matrix, and gpmlip's featurizers
  produce exactly such features. Storing atomic numbers there invites `x` to be overwritten
  or confused with features.
- `num_nodes` is inferred from `pos` without a warning (verified), so dropping `x` costs
  nothing.
- The quail adapter sets `x = numbers` (the same tensor, no copy).

**D4. Noise model, prior mean, MPtrj subsets.** These belong to milestones 2 and 4, as the
post says. One constraint for milestone 0: if the noise scales with atom count, the batch
needs `n_atoms` per graph. That is `ptr.diff()` and needs no new field.
