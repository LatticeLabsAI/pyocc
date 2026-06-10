# PyOCC: Modern Python CAD Library

[![Checks](https://github.com/LatticeLabsAI/pyocc/actions/workflows/check.yml/badge.svg)](https://github.com/LatticeLabsAI/pyocc/actions/workflows/check.yml)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenCASCADE](https://img.shields.io/badge/OpenCASCADE-7.9-green.svg)](https://www.opencascade.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**PyOCC** is a modern, Pythonic computer-aided design (CAD) library built on top of [pythonocc-core](https://github.com/tpaviot/pythonocc-core). It provides a clean, intuitive API for geometric modeling, visualization, and analysis while leveraging the power of the OpenCASCADE geometric modeling kernel.

## 🚀 Key Features

### **Clean Architecture**

- **Mixin-Based Design**: Compose functionality from reusable components
- **Lazy Evaluation**: Compute expensive operations only when needed
- **Type Safety**: Comprehensive type hints throughout the codebase
- **NumPy Integration**: Geometric data as NumPy arrays for scientific computing

### **Comprehensive Geometry Support**

- **3D Solids**: Volumes with Boolean operations (union, difference, intersection)
- **Surfaces & Faces**: UV-parameterized surfaces with curvature analysis
- **Curves & Edges**: Parametric curves with arc-length parameterization
- **Topological Analysis**: Rich connectivity queries and adjacency relationships

### **Multiple Visualization Backends**

- **Interactive 3D Viewer**: Cross-platform desktop visualization
- **Jupyter Integration**: WebGL-based notebook visualization
- **Offscreen Rendering**: Batch image generation and multi-view rendering
- **Custom Materials**: Advanced shading and lighting controls

### **Industrial I/O Support**

- **STEP/IGES**: Industry-standard CAD file formats
- **STL**: 3D printing and rapid prototyping
- **Native OCC**: High-performance binary format
- **Mesh Formats**: Triangle mesh export for analysis

---

## 📦 Installation

### Prerequisites

- conda or mamba (pythonocc-core is distributed via conda-forge only)
- Python 3.10 or higher
- pythonocc-core 7.9+ (OpenCASCADE), NumPy, SciPy

### Install from source

`pythonocc-core` (the OpenCASCADE bindings) is **not** available on PyPI — it is
distributed through conda-forge. Use the provided conda/mamba environment, which
also installs the visualization, Jupyter, and graph dependencies:

```bash
git clone https://github.com/LatticeLabsAI/pyocc.git
cd pyocc

# Create and activate the environment (mamba is faster; conda also works)
mamba env create -f environment.yml
mamba activate pyocc

# Install PyOCC itself (editable)
pip install -e .
```

> `pip install -e .` installs the pure-Python dependencies and PyOCC, but **not**
> OpenCASCADE — that comes from the conda environment above. A common mistake is
> `mamba create env pyocc`; the correct form is `mamba env create -f environment.yml`.

---

## 🏗️ Architecture

PyOCC uses a **mixin-based architecture** that composes functionality from specialized components:

```python
class Solid(Shape,
            VertexContainerMixin, WireContainerMixin, ShellContainerMixin,
            SurfacePropertiesMixin, VolumePropertiesMixin, TriangulatorMixin,
            BottomUpFaceIterator, BottomUpEdgeIterator):
    """A 3D solid composed from Shape plus capability mixins."""
    pass

# `Shape` already provides FaceContainerMixin, EdgeContainerMixin, and
# BoundingBoxMixin, so subclasses must NOT re-list them (doing so breaks the MRO).
```

### Core Mixins

| Mixin | Functionality |
| ----- | ------------- |
| `VertexContainerMixin` | Access and iterate over vertices |
| `EdgeContainerMixin` | Edge operations and adjacency queries |
| `FaceContainerMixin` | Face access with topological relationships |
| `BoundingBoxMixin` | Axis-aligned bounding box calculations |
| `SurfacePropertiesMixin` | Area, center of mass, moments of inertia |
| `VolumePropertiesMixin` | Volume calculations and mass properties |
| `TriangulatorMixin` | Triangle mesh generation |

---

## 📖 Quick Start

### Basic Shape Creation

```python
import numpy as np
from pyocc.solid import Solid
from pyocc.viewer import create_viewer

# Create a box
box = Solid.make_box(10, 20, 30)

# Create a sphere
sphere = Solid.make_sphere(radius=15, center=np.array([25, 0, 0]))

# Boolean operations (static methods taking two solids)
union_result = Solid.union(box, sphere)
difference_result = Solid.difference(box, sphere)

# Display the result
viewer = create_viewer()
viewer.display(union_result, color='blue', transparency=0.3)
viewer.show()
```

### Geometric Analysis

```python
# Geometric properties
volume = box.volume()
area = box.area()
center = box.center_of_mass()
bbox = box.box()

print(f"Volume: {volume}")
print(f"Surface Area: {area}")
print(f"Center of Mass: {center}")
print(f"Bounding Box: {bbox}")

# Topological queries
num_faces = box.num_faces()
faces = list(box.faces())
vertices = list(box.vertices())

print(f"Number of faces: {num_faces}")
print(f"Number of vertices: {len(vertices)}")
```

### Surface Analysis

```python
from pyocc.face import Face

# Get a face from the solid
face = next(box.faces())

# UV parameterization
u, v = 0.5, 0.5
point = face.point(u, v)
normal = face.normal(u, v)
curvature = face.gaussian_curvature(u, v)

# Closest point queries
query_point = np.array([5, 5, 5])
closest_data = face.find_closest_point_data(query_point)
print(f"Closest point: {closest_data.point}")
print(f"Distance: {closest_data.distance}")
```

### Curve Operations

```python
from pyocc.edge import Edge

# Create curves
start_point = np.array([0, 0, 0])
end_point = np.array([10, 10, 0])
line = Edge.make_line_from_points(start_point, end_point)

# Parametric evaluation
t = 0.5  # Parameter from 0 to 1
point = line.point(t)
tangent = line.tangent(t)
length = line.length()

# Arc creation
p1 = np.array([0, 0, 0])
p2 = np.array([1, 1, 0])
p3 = np.array([2, 0, 0])
arc = Edge.make_arc_of_circle(p1, p2, p3)
```

---

## 🎨 Visualization

### Interactive 3D Viewer

```python
from pyocc.viewer import Viewer

viewer = Viewer()

# Display with custom materials
viewer.display(box, color='red', transparency=0.2)
viewer.display(sphere, color='blue', material='metal')

# Lighting and shading
viewer.add_directional_light(direction=[1, 1, -1], intensity=0.8)
viewer.use_phong_shading()
viewer.enable_antialiasing()

# Background
viewer.set_background_gradient('white', 'lightblue')

viewer.show()
```

### Offscreen Rendering

```python
from pyocc.viewer import OffscreenRenderer

renderer = OffscreenRenderer(width=1920, height=1080)
renderer.display(union_result, color='gold')
renderer.set_camera_position(eye=[50, 50, 50], target=[0, 0, 0])

# Render single image
image = renderer.render()
renderer.save_image('output.png')

# Multi-view rendering
views = renderer.render_multiple_views([
    {'eye': [100, 0, 0], 'target': [0, 0, 0]},
    {'eye': [0, 100, 0], 'target': [0, 0, 0]},
    {'eye': [0, 0, 100], 'target': [0, 0, 0]}
])
```

### Jupyter Integration

```python
from pyocc.jupyter_viewer import JupyterViewer

# In a Jupyter notebook
viewer = JupyterViewer(width=800, height=600)
viewer.display(box, color='orange')
viewer.display(sphere, color='cyan', transparency=0.5)
viewer.show()  # Displays interactive WebGL widget
```

---

## 📁 File I/O

### Supported Formats

```python
from pyocc.io import load_step, save_step, load_stl, save_stl

# STEP files (industry standard)
shapes = load_step('model.step')
save_step([box, sphere], 'output.step')

# STL files (3D printing)
mesh_shape = load_stl('part.stl')
save_stl(box, 'box.stl', linear_deflection=0.1)

# Native OCC format (fastest)
box.save_to_occ_native('box.brep')

# Multiple shapes
Solid.save_shapes_to_occ_native('assembly.brep', [box, sphere])
```

### Mesh Generation

```python
# Generate triangle mesh
vertices, triangles = box.get_triangles()
print(f"Mesh: {len(vertices)} vertices, {len(triangles)} triangles")

# Customize tessellation
box.triangulate_all_faces(linear_deflection=0.01, angular_deflection=0.1)
refined_vertices, refined_triangles = box.get_triangles()
```

---

## 🔬 Advanced Features

### Topological Graph Analysis

```python
from pyocc.graph import face_adjacency, vertex_adjacency

# Create NetworkX adjacency graphs for analysis
face_graph = face_adjacency(box)
vertex_graph = vertex_adjacency(box)

# NetworkX integration
import networkx as nx
print(f"Face graph has {face_graph.number_of_nodes()} nodes")
print(f"Graph diameter: {nx.diameter(face_graph)}")
```

### Custom Transformations

```python
# Geometric transformations
translated = box.translate(np.array([10, 0, 0]))
rotated = box.rotate_axis_angle(axis=[0, 0, 1], angle=np.pi/4)
scaled = box.scale(np.array([2, 1, 0.5]))

# Matrix transformations
transform_matrix = np.array([
    [1, 0, 0, 10],  # Translation in X
    [0, 1, 0, 0],   # No change in Y
    [0, 0, 1, 5],   # Translation in Z
])
transformed = box.transform(transform_matrix)
```

### Parametric Surfaces

```python
# UV grid evaluation
face = next(box.faces())
u_values = np.linspace(0, 1, 20)
v_values = np.linspace(0, 1, 20)

# Evaluate points on surface
points = []
normals = []
for u in u_values:
    for v in v_values:
        point = face.point(u, v)
        normal = face.normal(u, v)
        points.append(point)
        normals.append(normal)

points = np.array(points)
normals = np.array(normals)
```

### Batch Processing

```python
from pyocc.batch.render_multiview import render_multiple_shapes

# Process multiple shapes
shapes = [box, sphere, union_result]
render_configs = [
    {'color': 'red', 'transparency': 0.2},
    {'color': 'blue', 'transparency': 0.2},
    {'color': 'green', 'transparency': 0.2}
]

# Batch render multiple views
render_multiple_shapes(shapes, render_configs, output_dir='renders/')
```

---

## 🧪 Testing and Validation

PyOCC includes comprehensive testing for geometric operations:

```python
# Geometric validation
assert box.valid()  # Check geometric validity
assert box.volume() > 0  # Ensure positive volume
assert box.is_closed()  # Verify no boundary edges

# Topological consistency
analyzer = box.check_unique_oriented_edges()
assert analyzer  # All edges properly oriented
```

---

## 🏗️ Project Structure

```text
pyocc/
├── src/pyocc/
│   ├── base.py              # Core mixin classes
│   ├── shape.py             # Base shape class
│   ├── solid.py             # 3D volume operations
│   ├── face.py              # Surface operations
│   ├── edge.py              # Curve operations
│   ├── wire.py              # Connected edges
│   ├── vertex.py            # Point operations
│   ├── viewer.py            # 3D visualization
│   ├── jupyter_viewer.py    # Notebook integration
│   ├── io.py                # File I/O operations
│   ├── geometry/            # Geometric utilities
│   │   ├── interval.py      # 1D intervals
│   │   ├── box.py           # Bounding boxes
│   │   ├── mesh_utils.py    # Triangle meshes
│   │   └── geom_utils.py    # Coordinate conversion
│   ├── batch/               # Batch processing
│   └── analysis/            # Analysis tools
├── tests/                   # Comprehensive test suite
├── examples/                # Usage examples
└── docs/                    # Documentation
```

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
git clone https://github.com/LatticeLabsAI/pyocc.git
cd pyocc
mamba env create -f environment.yml
mamba activate pyocc
pip install -e .
pytest
```

### Code Style

- Follow PEP 8 guidelines
- Use type hints for all public APIs
- Comprehensive docstrings (Google style)
- Mixin composition over inheritance

---

## 📚 Documentation

- **API Reference**: [docs/api/](docs/api/)
- **Examples**: [examples/](examples/)
- **Developer Guide**: [docs/developer_guide.md](docs/developer_guide.md)
- **Architecture Guide**: [docs/architecture.md](docs/architecture.md)

---

## 🙏 Acknowledgments

- **OpenCASCADE**: The geometric modeling kernel powering PyOCC
- **pythonocc-core**: Python bindings for OpenCASCADE
- **occwl**: Original inspiration for the API design
- **NumPy**: Scientific computing foundation

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

- **Name**: Ryan O'Boyle
- **GitHub**: [@LayerDynamics](https://github.com/LayerDynamics)
- **Email**: [layerdynamics@proton.me](layerdynamics@proton.me)

---

## 🔗 Links

- [Architecture Guide](docs/architecture.md)
- [Developer Guide](docs/developer_guide.md)
- [OpenCASCADE Technology](https://www.opencascade.com/)
- [pythonocc-core](https://github.com/tpaviot/pythonocc-core)
- [Issue Tracker](https://github.com/LatticeLabsAI/pyocc/issues)

---

*PyOCC: Making CAD programming accessible, powerful, and Pythonic.*
