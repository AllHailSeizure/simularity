# AGENTS.md

Standing rules for agents working in this repository, plus the exact
build and test commands. Repo-wide invariants only — feature specs live
in issues, usage docs in `README.md`.

## Layout and naming

- Python package: `src/simularity/<domain>/` (`bl`, `ks`, `disc`,
  `reference`, `xmm`), shipped via `wheel.packages = ["src/simularity"]`
  in `pyproject.toml`. C++20 core in `cpp/`, Python tests in `tests/`,
  utilities in `scripts/`.
- Never create top-level milestone folders (`m[0-9]+/`). Enforced by the
  `Hygiene` CI job (`scripts/repo_hygiene.py`).
- Never expose milestone labels (`M1`–`M7`, `m1`–`m7`) in public module
  names, CLI help, docstrings, `pyproject.toml`, or `README.md`.
  (`renders/m2/`, `renders/m5/` are legacy data paths, not public API.)

## Exact commands

```bash
# Install deps and rebuild the C++20 pybind11 extension (required after
# any change under cpp/):
python3 -m pip install -r requirements.txt pytest scikit-build-core pybind11
python3 -m pip install --no-build-isolation -e .

# Python tests: fully offline, no network calls or heavy renders (~2 min).
python3 -m pytest

# C++ core tests (CTest):
cmake -S . -B build/ctest -DCMAKE_BUILD_TYPE=Release -DSIMULARITY_BUILD_PYTHON=OFF -DSIMULARITY_BUILD_TESTS=ON
cmake --build build/ctest --parallel
ctest --test-dir build/ctest --output-on-failure

# Wheel build and smoke test (install into a scratch venv first):
python3 -m pip wheel . -w dist/ --no-deps
python3 -m pip install --force-reinstall dist/simularity-*.whl
python3 <path-to-checkout>/scripts/wheel_smoke.py

# Repo hygiene gates (the Hygiene CI job runs exactly this):
python3 scripts/repo_hygiene.py
```

## Physics and validation conventions

- Ingoing Kerr–Schild sign conventions; geometric units G = c = 1
  internally. Convert at physical-unit boundaries only, with explicit
  r_g = GM/c^2.
- Pure refactors never change physics results. C++20 fast paths keep
  strict parity with the Python/SciPy reference solvers; parity is
  enforced in `tests/` and CTest, not by inspection.
- Never silently lower a resolution, tolerance, or validation gate to
  make a run finish faster. If a spec omits a production resolution,
  ask or fail loud — do not default to a thumbnail.

## Branch, output and data hygiene

- PRs target `master` (never `main`).
- Top-level markdown (`README.md`, `AGENTS.md`, any `/*.md`) ships
  alone: a PR that edits a top-level `.md` file must edit only
  top-level `.md` files — never slip doc edits into a code PR.
  Enforced by the `Hygiene` CI job's PR diff check.
- Output paths default to writable `Path.cwd()` locations, never into
  `site-packages`.
- Never commit `.npz` archives (`.gitignore` rule plus the `Hygiene` CI
  job). Raw downloads and hit-map caches live under git-ignored `data/`.
- Committed renders under `renders/` are at least 512 x 512; non-square
  composite/plot figures pass at >= 512^2 area. The legacy 64 x 64
  `renders/m5/` set is allowlisted in `scripts/repo_hygiene.py` with a
  TODO to re-render. Enforced by the `Hygiene` CI job.

## CI checks (`.github/workflows/`)

- `Hygiene` (`ci.yml`): `scripts/repo_hygiene.py` — top-level `m[0-9]+/`
  dirs, tracked `*.npz`, undersized `renders/` PNGs.
- `Tests` (`ci.yml`): editable install, CTest, `python3 -m pytest`.
- `Build wheels on <os>` (`wheels.yml`): cibuildwheel matrix running
  `scripts/wheel_smoke.py` as the wheel test command.
