# Contributing

`causalrl` accepts focused fixes, reference-validated causal algorithms, benchmark
improvements, and documentation corrections.

## Development Setup

```bash
git clone https://github.com/raphaelrrcoelho/causalrl.git
cd causalrl
uv sync --extra dev --extra docs
uv run --extra dev pytest
uv run --extra dev ruff check .
uv run --extra dev pyright src
uv run --extra docs mkdocs build --strict
```

The full suite takes several minutes because a dozen tests train torch models. For a quick local
loop, skip them with `uv run --extra dev pytest -m "not slow" --no-cov`; CI always runs everything.
After adding, removing or moving a top-level export in `src/causalrl/__init__.py`, regenerate the
type-checking import block with `python tools/sync_exports.py`.

## Expectations

- Add tests before changing behavior.
- Cite a primary source for implemented causal algorithms and include oracle fixtures or
  reproducible benchmark evidence where applicable.
- State method assumptions in public APIs and documentation; do not present experimental
  helpers as validated estimators.
- Keep new public API changes typed and documented.

## Pull Requests

Describe the causal or software contract changed, the evidence used for validation, and the
commands run. Small, reviewable changes are preferred.
