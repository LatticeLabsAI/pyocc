# PyOCC Architecture

PyOCC is a Pythonic wrapper around **pythonocc-core**, the Python bindings for the
OpenCASCADE geometry kernel. Its job is to present the kernel's `TopoDS_Shape`
topology through a clean, object-oriented, NumPy-friendly API. This document
describes the big-picture design — the pieces that span multiple files.

## The wrapping contract

Every PyOCC shape wraps a single OpenCASCADE `TopoDS_Shape`:

- The raw kernel object is stored on `self._shape`.
- `.topods_shape()` returns it; typed accessors (`.topods_solid()`,
  `.topods_face()`, …) return the down-cast form.
- Geometric data crosses the boundary as NumPy arrays (points, normals,
  transforms), never as raw `gp_*` objects.

To implement new geometry behavior you follow the same pattern every method uses:
get the raw object with `.topods_shape()`, operate on it with `OCC.Core.*`, and
wrap the result back into a PyOCC class with `Shape.pyocc_shape(result)`.

```text
+-------------------+     .topods_shape()      +------------------------+
|  PyOCC wrapper    | -----------------------> |  OCC.Core operation    |
|  (Solid, Face, …) |                          |  (BRepAlgoAPI, etc.)   |
|                   | <----------------------- |                        |
+-------------------+   Shape.pyocc_shape()    +------------------------+
```

### The `pyocc_shape` factory

`Shape.pyocc_shape(topods_shape)` (alias `Shape.create_from_topods`) inspects
`ShapeType()` and returns the matching wrapper. A shape obtained from a file
reader or a topology explorer reports the correct `ShapeType()` but is still a
plain `TopoDS_Shape`, so the factory **down-casts** it (`topods.Solid(...)`,
`topods.Compound(...)`, …) before constructing the wrapper — the concrete
wrappers' `isinstance` checks require the specific type.

## Shape hierarchy

Every concrete shape subclasses `Shape` (in `shape.py`) and additionally mixes in
only the container mixins that `Shape` does **not** already provide.

```text
Shape(FaceContainerMixin, EdgeContainerMixin, BoundingBoxMixin)
  |
  +-- Vertex(Shape)
  +-- Edge(Shape, VertexContainerMixin)
  +-- Wire(Shape, VertexContainerMixin)
  +-- Face(Shape, EdgeContainerMixin, VertexContainerMixin, WireContainerMixin,
  |        SurfacePropertiesMixin, BoundingBoxMixin)
  +-- Shell(Shape, VertexContainerMixin, WireContainerMixin, SurfacePropertiesMixin)
  +-- Solid(Shape, VertexContainerMixin, WireContainerMixin, ShellContainerMixin,
  |         SurfacePropertiesMixin, VolumePropertiesMixin, TriangulatorMixin,
  |         BottomUpFaceIterator, BottomUpEdgeIterator)
  +-- Compound(Shape, BottomUpFaceIterator, BottomUpEdgeIterator,
               ShellContainerMixin, SolidContainerMixin, SurfacePropertiesMixin,
               TriangulatorMixin, VertexContainerMixin, VolumePropertiesMixin,
               WireContainerMixin)
```

> **MRO rule:** because `Shape` already linearizes
> `FaceContainerMixin -> EdgeContainerMixin -> BoundingBoxMixin`, a subclass must
> **not** re-list those mixins. Doing so forces a conflicting ordering and Python
> raises a C3 `TypeError: Cannot create a consistent MRO`. List only the *other*
> mixins the type needs.

Operations shared by all shapes live on `Shape`: `translate`, `scale`,
`rotate_axis_angle`, `transform`, `valid`, `reversed`, `find_closest_point_data`,
`save_to_occ_native`. Add cross-shape behavior there. To add a capability to a
*subset* of shapes, add or reuse a mixin in `base.py`.

### Mixin composition (`base.py`)

`base.py` holds the reusable capability mixins:

| Mixin | Provides |
| ----- | -------- |
| `VertexContainerMixin` / `EdgeContainerMixin` / `FaceContainerMixin` / `WireContainerMixin` / `ShellContainerMixin` / `SolidContainerMixin` | De-duplicated iteration and counts over sub-shapes of a given type, plus `*_from_*` connectivity queries |
| `BoundingBoxMixin` | Axis-aligned bounding box (`box()`) |
| `SurfacePropertiesMixin` | `area()`, `center_of_mass()`, moments |
| `VolumePropertiesMixin` | `volume()` and mass properties |
| `TriangulatorMixin` | `triangulate_all_faces()`, `get_triangles()` |
| `BottomUpFaceIterator` / `BottomUpEdgeIterator` | Adjacency iteration from a child up to its parents |
| `TopologyUtils` | Static helpers for raw `TopExp_Explorer` traversal |

Container iteration uses `TopTools_IndexedMapOfShape` to deduplicate — a raw
`TopExp_Explorer` over a solid visits each edge once per adjacent face, so any
connectivity query must dedupe to avoid double counting.

### Circular-import discipline

The shape modules reference each other, which would create import cycles if done
naively. The codebase resolves this in two ways:

- `base.py` guards cross-shape imports behind `TYPE_CHECKING`.
- `shape.py` imports the concrete wrappers **lazily inside `pyocc_shape()`**, so
  the wrapper modules can safely `from .shape import Shape` at module top level.

When adding imports between shape modules, follow this pattern; a naive top-level
`from .face import Face` can reintroduce a cycle.

## Uniform contracts

### `find_closest_point_data`

Every shape returns the same 3-tuple, indexable as `[0] / [1] / [2]`:

```text
(point: np.ndarray, middle, distance: float)
```

`middle` is the curve parameter (Edge/Wire), the closest sub-`Face` (Solid /
Face / Shell), or `None` (Vertex). It is never a dict.

## Subsystem map (`src/pyocc/`)

- **Topology core** — `shape.py`, `vertex.py`, `edge.py`, `wire.py`, `face.py`,
  `shell.py`, `solid.py`, `compound.py`: the shape hierarchy plus Boolean,
  transform, and query operations.
- **Parametric design** — `plane.py`, `sketch.py`, `constraints.py`
  (`Constraint` / `ConstraintType` sketch constraints).
- **Analysis & identity** — `comparison.py` (shape hashing, `shapes_equal`,
  `shape_similarity`), `entity_mapper.py`, `edge_data_extractor.py`, `graph.py`
  (NetworkX face/vertex adjacency), `analysis/section.py` (planar sectioning),
  `uvgrid.py` (surface/curve sampling, `UniformGrid`).
- **Visualization** — `viewer.py` (interactive desktop viewer + `OffscreenRenderer`),
  `jupyter_viewer.py` (WebGL notebook widget), `display_data.py` (display-state
  dataclasses), `batch/render_multiview.py` (multi-view batch rendering).
- **I/O** — `io.py`: STEP / IGES / STL / native BREP load and save.
- **Context** — `context.py`: `PyOCCContext` (tolerances, deflections, coordinate
  system) scoped by `PyOCCContextManager`.
- **ParaQL** — `ast.py`: a self-contained SQL-like *Parametric Query Language*
  (`QueryParser`, `parse_query`, a full SELECT/JOIN/WHERE/aggregation AST). It is
  exported from the package but not yet wired into shape querying.
- **Geometry utilities** — `geometry/`: `interval.py` (1D `Interval`, accessors
  `.a`/`.b`), `box.py` (`Box`), `arc_length_param_finder.py`, `tri_utils.py`,
  `geom_utils.py` (coordinate conversion), `mesh_utils.py`.

## Environment note

`pythonocc-core` ships only through conda-forge, so PyOCC must run inside a
conda/mamba environment built from `environment.yml`. `pip install -e .` installs
the pure-Python dependencies and the package itself but **not** OpenCASCADE. See
the [developer guide](developer_guide.md) for setup.
