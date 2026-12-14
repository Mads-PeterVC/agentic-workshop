# gpmlip

Machine-learning interatomic potentials with Gaussian processes, in
[torch](https://pytorch.org). Energies in eV, positions in Å, forces in eV/Å.

Developed with an AI agent such as Claude Code. Tests, linting and type
checking are configured, so the agent and you get the same pass/fail signal
after every change, and a Quarto site in `docs/` holds the spec and the
validation documents.

| Tool | What it checks | Run it with |
|---|---|---|
| [pytest](https://docs.pytest.org) + [hypothesis](https://hypothesis.readthedocs.io) | Does the code do what the tests say? | `pixi run test` |
| [ruff](https://docs.astral.sh/ruff) | Common mistakes and formatting | `pixi run lint` |
| [mypy](https://mypy.readthedocs.io) | Type annotations and interfaces | `pixi run typecheck` |
| [Quarto](https://quarto.org) | Validation documents run on real examples | `pixi run docs` |

`pixi run check` runs the first three. CI runs it, and renders `docs/`, on
every push.

## Layout

```
pyproject.toml   package metadata, pixi environment and tasks, tool configuration
CLAUDE.md        instructions Claude Code reads at the start of every session
src/gpmlip/                 GP model, structures, observations, and prediction
src/gpmlip/featurizers/     atomistic feature interfaces and implementations
src/gpmlip/kernels/         kernels and kernel composition
src/gpmlip/inference/       fitting and posterior inference backends
tests/           pytest tests
docs/            Quarto site: spec, theory, validation documents
```

## Adding dependencies

```bash
pixi add --pypi scipy            # a dependency of the package (goes in [project])
pixi add --pypi --feature dev pytest-cov   # a development tool
pixi add some-conda-package      # from conda-forge, e.g. compilers or non-Python libraries
```

## Claude Code skills

`.claude/settings.json` enables the group's
[git plugin](https://github.com/tolborg-group/group-skills). Run
`pixi run setup-claude` once to install it, then `pixi run sync` to commit,
pull and push with Claude's help.
