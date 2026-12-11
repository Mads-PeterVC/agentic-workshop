# CLAUDE.md

Read at the start of every session. Keep it short: only what should shape
decisions in every session. Add a line whenever the agent gets something wrong
twice.

## Project
gpmlip: machine-learning interatomic potentials with Gaussian processes, built
on gpytorch. It fits energies and forces of atomic structures from reference
(e.g. DFT) data, and predicts them with uncertainties.
Spec, theory and validation documents live in docs/ (Quarto).
Correctness first, then speed.

## Done means
- `pixi run check` passes (ruff, mypy, pytest)
- `pixi run docs` renders without errors
- New behaviour has a test; new physics has a validation document in docs/validation/

## Conventions
- Units as in ASE: energies in eV, positions in Å, forces in eV/Å
- Positions and forces have shape (n_atoms, 3)
- float64 by default; float32 only where a milestone says so
- Type-annotate all functions
- One commit per logical change; the message says why
- Add dependencies with `pixi add --pypi <package>` so they go in pyproject.toml

## Never
- Tune a constant or tolerance to make a test pass. Stop and report the discrepancy.
- Skip, delete or weaken a failing test
- Silence a ruff or mypy error with an ignore comment without saying why

## Stop and ask
- After three failed attempts at the same fix
- If the spec in docs/ looks wrong or incomplete
- Before changing a public function's signature
