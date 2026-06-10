# Contributing to PyOCC

Thanks for your interest in improving PyOCC! This guide covers how to set up a
development environment, run the test suite, and the architectural conventions
the codebase relies on.

## Development environment

PyOCC is built on **pythonocc-core**, the OpenCASCADE Python bindings, which are
distributed **only through conda-forge** (they are *not* pip-installable). You
must therefore develop inside a conda/mamba environment.

```bash
# Create the environment (mamba is faster; conda works too)
mamba env create -f environment.yml
mamba activate pyocc

# Install PyOCC itself in editable mode
pip install -e .
```

> The environment name (`pyocc`) comes from `environment.yml`. The common
> mistake `mamba create env pyocc` passes `env` and `pyocc` as *package* names —
> always use the `env create -f environment.yml` form.

`environment.yml` pins only `python>=3.9`, so a fresh solve currently resolves to
a recent Python (3.14) and OpenCASCADE 7.9.x. The package targets Python
**>=3.10** (see `pyproject.toml`).

## Running the tests

```bash
pytest                                              # full suite
pytest tests/src/pyocc/solid_test.py                # one file
pytest tests/src/pyocc/solid_test.py::SolidTest::test_make_box   # one test
pytest --cov=pyocc tests/                           # with coverage
```

Tests live under `tests/src/pyocc/` mirroring the `src/pyocc/` layout, are named
`*_test.py`, and are mostly `unittest.TestCase` subclasses (a few are plain
`pytest` classes using `setup_method`). They build OCC primitives directly and
assert on real geometry/topology — keep new tests in that style.

A change is not complete until `pytest` passes with no new failures.

## Code style

```bash
ruff check src tests   # lint + import order (add --fix to sort imports)
black src tests        # format (line length 100)
git ls-files '*.md' | xargs pymarkdown scan   # markdown lint (rules in pyproject)
mypy src/pyocc         # type check (lenient; OCC.* is ignored)
```

- Follow PEP 8; line length is **100** (configured in `pyproject.toml`).
- Use type hints on public APIs and Google-style docstrings.
- Match the surrounding code's idioms and comment density.

The CI `Checks` workflow gates on `ruff` (lint + import order), `black --check`,
and `pymarkdown` (markdown lint), then runs `pytest` under Xvfb (a virtual display,
so the offscreen-render tests execute). `mypy` runs informationally for now, since
the OCC-heavy code still carries type debt.

## Architecture conventions

Read `docs/architecture.md` for the full picture. The conventions most likely to
trip you up:

### Every shape wraps a `TopoDS_Shape`

Each wrapper stores the underlying OpenCASCADE shape in `self._shape` and exposes
it via `.topods_shape()`. To add geometry behavior: get the raw object with
`.topods_shape()`, operate with `OCC.Core.*`, and wrap the result back into the
appropriate PyOCC class. Geometric data crosses the boundary as NumPy arrays.

### Shape hierarchy and mixins

Every concrete shape — `Vertex`, `Edge`, `Wire`, `Face`, `Shell`, `Solid`,
`Compound` — subclasses `Shape` and additionally mixes in only the container
mixins that `Shape` does **not** already provide. `Shape` supplies
`FaceContainerMixin`, `EdgeContainerMixin`, and `BoundingBoxMixin`, so a subclass
must **not** re-list those — doing so re-triggers a C3 MRO `TypeError`. List the
*other* mixins the type needs, e.g. `class Edge(Shape, VertexContainerMixin)`.

Operations shared across all shapes (`translate`, `scale`, `rotate_axis_angle`,
`transform`, `valid`, `reversed`, `find_closest_point_data`,
`save_to_occ_native`) live on `Shape` — add cross-shape behavior there, not per
class. To add a capability to a subset of shapes, add or reuse a mixin in
`base.py`.

### Circular-import discipline

The shape modules import each other. `base.py` guards cross-shape imports behind
`TYPE_CHECKING`, and `shape.py` imports the concrete wrappers **lazily inside
`pyocc_shape()`** so that those modules can import `Shape` at module top level.
When adding imports between shape modules, follow this pattern — a naive
top-level `from .face import Face` can reintroduce an import cycle.

### `find_closest_point_data` contract

All shapes return the same 3-tuple `(point, middle, distance)` (indexable
`[0]/[1]/[2]`), where `middle` is the parameter (Edge/Wire), the closest
sub-`Face` (Solid/Face/Shell), or `None` (Vertex). Never return a dict.

## Pull requests

1. Branch off `main`.
2. Keep changes focused; match existing style.
3. Add or update tests for any behavior change, and a regression test for any
   bug fix.
4. Ensure `pytest` is green and run the formatters before opening the PR.
5. Describe what changed and why.

By contributing you agree that your contributions are licensed under the
project's [MIT License](LICENSE).
