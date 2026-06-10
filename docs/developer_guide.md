# PyOCC Developer Guide

A practical guide to working on PyOCC: environment setup, the test/lint loop, and
how to extend the library without tripping over its conventions.

## Environment setup

`pythonocc-core` (the OpenCASCADE bindings) is distributed **only through
conda-forge** — it is not pip-installable. Develop inside a conda/mamba
environment:

```bash
mamba env create -f environment.yml   # creates the `pyocc` env (conda also works)
mamba activate pyocc
pip install -e .                       # install PyOCC itself, editable
```

`environment.yml` pins only `python>=3.9`, so a fresh solve currently resolves to
a recent Python (3.14) and OpenCASCADE 7.9.x. The package targets Python
**>=3.10** (`pyproject.toml`).

> Use `mamba env create -f environment.yml`. The common mistake
> `mamba create env pyocc` passes `env` and `pyocc` as *package names*.

## The test / lint loop

```bash
pytest                                              # full suite
pytest tests/src/pyocc/solid_test.py                # one file
pytest tests/src/pyocc/solid_test.py::SolidTest::test_make_box   # one test
pytest --cov=pyocc tests/                           # coverage

ruff check src tests   # lint + import order (add --fix to sort imports)
black src tests        # format (line length 100)
git ls-files '*.md' | xargs pymarkdown scan   # markdown lint (rules in pyproject)
mypy src/pyocc         # type check (lenient; OCC.* ignored)
```

A change is complete only when `pytest` is green with no new failures. Add a
regression test for every bug fix and a test for every behavior change.

### Test conventions

Tests live under `tests/src/pyocc/` mirroring `src/pyocc/`, are named `*_test.py`,
and are mostly `unittest.TestCase` subclasses (a few use plain `pytest` classes
with `setup_method`). They build OCC primitives directly and assert on real
geometry/topology. **Assert on values, not just shapes** — a bare-`except`
fallback elsewhere in the code can silently mask a broken computation that a
shape-only assertion would miss.

## Project layout

```text
src/pyocc/            # the package (src layout; installed via pip install -e .)
  shape.py            # Shape base class + pyocc_shape() factory
  base.py             # capability mixins (containers, properties, triangulator)
  {vertex,edge,wire,face,shell,solid,compound}.py   # concrete shapes
  io.py               # STEP / IGES / STL / BREP load & save
  viewer.py, jupyter_viewer.py, display_data.py, batch/   # visualization
  graph.py, comparison.py, entity_mapper.py, uvgrid.py    # analysis
  analysis/section.py # planar sectioning
  context.py          # tolerances / coordinate-system context
  ast.py              # ParaQL query language
  geometry/           # Interval, Box, mesh & coordinate utilities
tests/src/pyocc/      # tests, mirroring src/pyocc/
examples/             # runnable example scripts
docs/                 # this documentation
```

There must **not** be an `__init__.py` at the repository root — it would shadow
the installed `src/pyocc` package during pytest collection.

## Extending PyOCC

### Add a method shared by all shapes

Put it on `Shape` (`shape.py`). It will be available on every wrapper. Use
`self._shape` for the raw object and `Shape.pyocc_shape(result)` to wrap results.

### Add a capability for a subset of shapes

Add (or reuse) a mixin in `base.py` and mix it into the relevant classes. Do
**not** re-list `FaceContainerMixin`, `EdgeContainerMixin`, or `BoundingBoxMixin`
in a subclass — `Shape` already provides them and re-listing breaks the MRO.

### Add a new shape type

1. Create `src/pyocc/<thing>.py` with `from .shape import Shape` and the
   type-specific mixins it needs.
2. Set `self._shape` in `__init__` (validate the `TopoDS_*` type).
3. Register it in `Shape.pyocc_shape()` — remember to **down-cast**
   (`topods.<Thing>(topods_shape)`) before constructing the wrapper.
4. Export it from `src/pyocc/__init__.py`.
5. Add a `tests/src/pyocc/<thing>_test.py`.

## Gotchas (mostly OpenCASCADE version drift)

The codebase was originally written against an older OCC/numpy. When touching
these areas, prefer the patterns already proven elsewhere in the tree:

- **Triangulation:** read a face's mesh with `BRep_Tool.Triangulation(face,
  location)` and the `NbNodes()/Node(i)` + `NbTriangles()/Triangle(i).Get()`
  accessors (the pre-7.6 `Nodes()`/`IsNull()` API is gone). See
  `geometry/mesh_utils.py` and `base.py:get_triangles`.
- **Down-casting:** a shape from a reader/explorer is a generic `TopoDS_Shape`;
  down-cast with `topods.Solid(...)` etc. before passing it to a wrapper whose
  `__init__` checks `isinstance`.
- **`Interval`** exposes `.a` / `.b` (and `middle()`, `length()`,
  `interpolate()`, `normalize()`) — there is no `.start` / `.end`.
- **Dataclasses:** Python 3.11+ rejects mutable defaults; use
  `field(default_factory=lambda: np.array([...]))` for array fields.

## Continuous integration

Three workflows live in `.github/workflows/`:

- **`check.yml`** — provisions the conda env with micromamba; gates on `ruff`
  (lint + import order), `black --check`, and `pymarkdown` (markdown lint); runs
  `mypy` informationally; and runs `pytest` under Xvfb (a virtual display) so the
  offscreen-render tests execute.
- **`build.yml`** — builds the sdist + wheel, validates them with `twine`, and
  smoke-imports the built wheel inside a conda env.
- **`publish.yml`** — on a published GitHub Release, builds and uploads to PyPI
  via Trusted Publishing (OIDC). See the comments in that file for the one-time
  PyPI setup.

`ruff` and `black` are blocking; only `mypy` remains informational while the
OCC-heavy code's type debt is worked down.
