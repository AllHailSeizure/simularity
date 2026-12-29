# AGENTS.md

Standing rules for agents working in this repository, plus the exact
build and test commands. Repo-wide invariants only — feature specs live
in issues, usage docs in `README.md`.

## Layout and naming

- Python package: `src/simularity/<domain>/` (`bl`, `ks`, `disc`,
  `xmm`, `transfer`, `instruments`), shipped via
  `wheel.packages = ["src/simularity"]` in `pyproject.toml`. The native engine is an exact, immutable GRITE snapshot in `vendor/grite/` with `PIN.json`. Never edit that snapshot directly: implement engine changes in GRITE, complete review/CI, then use the pin importer against the reviewed full commit. Python application tests are in `tests/`; utilities are in `scripts/`. Independent solver tests belong in GRITE.
- Never create top-level milestone folders (`m[0-9]+/`). Enforced by the
  `Hygiene` CI job (`scripts/repo_hygiene.py`).
- Never expose milestone labels (`M1`–`M7`, `m1`–`m7`) in public module
  names, CLI help, docstrings, `pyproject.toml`, or `README.md`.
  (`renders/m2/`, `renders/m5/` are legacy data paths, not public API.)

## Exact commands

```bash
# Install deps and rebuild the C++20 pybind11 extension (required after
# any change to the approved GRITE pin):
python3 -m pip install -r requirements.txt pytest scikit-build-core pybind11
python3 -m pip install --no-build-isolation -e .

# Python tests: fully offline, no network calls or heavy renders (~2 min).
python3 -m pytest

# Verify the bundled engine snapshot before rebuilding:
python3 scripts/vendor_grite.py --verify
# Run canonical pinned native CTest without a second maintained solver:
cmake -S vendor/grite -B build/grite-ctest -DCMAKE_BUILD_TYPE=Release
cmake --build build/grite-ctest --config Release --parallel 2
ctest --test-dir build/grite-ctest -C Release --output-on-failure --no-tests=error
# Required CI also checks out GRITE's exact pinned independent reference and
# runs its canonical parity suite against the installed application binary.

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
- Pure refactors never change physics results. GRITE owns numerical algorithms, native CTest and independent reference parity. Simularity requires the pinned native CTest suite on all three platforms and the independent canonical reference suite against the installed application binary, plus explicit adapter parity for worldlines and volumetric transfer. It owns instrument and archive tests. Never route a failed native request to an independent reference solver.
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
  composite/plot figures pass at >= 512^2 area. Enforced by the
  `Hygiene` CI job.

## Execution, branching, and renders

- **Develop independent milestones on parallel branches immediately.**
  Do not wait for unrelated releases, `README.md` updates, or slow
  renders to finish before branching off `master` and opening PRs; only
  coordinate merge order when cutting a tagged release.
- **Never run heavy simulations or multi-frame renders inside a code PR.**
  Code PRs only run fast, offline verification (analytic invariants,
  engine parity in GRITE, small-grid observatory integration) and merge as soon as exact-current-head review and CI pass.
- **Separate verification runs from git.** Long physics verification
  simulations run outside code PRs: post quantitative metrics and
  findings on the tracking issue and close verification-only issues
  directly—not every issue needs a PR, and simulation outputs/matrices
  do not belong in git.
- **Verification grids vs. showcase images:** Use fast
  physics-appropriate grids (`64×64`–`256×256`) for verification runs
  nobody is framing; reserve committed `renders/` (`>= 512×512`)
  strictly for human-facing showcase figures (such as `README.md` hero
  images).
- **Delete unneeded legacy render matrices instead of re-rendering them:**
  Never treat the `>= 512×512` `Hygiene` PNG check as a mandate to bulk
  re-render legacy `renders/` folders—remove unneeded legacy matrices
  instead.

## CI checks (`.github/workflows/`)

- `Hygiene` (`ci.yml`): `scripts/repo_hygiene.py` — top-level `m[0-9]+/`
  dirs, tracked `*.npz`, undersized `renders/` PNGs.
- `Tests` (`ci.yml`): installed application and `python3 -m pytest` on Linux and Windows, exact pinned native CTest/installed consumer on Linux, Windows and macOS, and the independent GRITE reference parity job against the installed application binary. The reference checkout is CI-only, not a runtime dependency.
- `Build wheels on <os>` (`wheels.yml`): cibuildwheel matrix running
  `scripts/wheel_smoke.py` as the wheel test command.
