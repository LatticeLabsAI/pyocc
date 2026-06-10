"""
Python OpenCASCADE wrapper library.

PyOCC provides a Pythonic, modular interface to the OpenCASCADE geometry kernel.
It wraps the underlying C++ library with a clean, object-oriented API that follows
Python conventions and idioms.

The library is organized around core shape types (Vertex, Edge, Wire, Face, Shell, Solid)
that use mixins to provide reusable functionality across different geometric entities.
"""

__version__ = "0.1.0"

# Analysis modules
from .analysis.section import (
    SectionResult,
    SectionType,
    analyze_section_properties,
    create_multiple_sections,
    create_planar_section,
    find_section_at_point,
    section_along_curve,
)

# AST and query parsing
from .ast import (
    AggregationExpression,
    AggregationType,
    BinaryExpression,
    ColumnReference,
    Expression,
    FromClause,
    FunctionCall,
    GroupByClause,
    HavingClause,
    JoinClause,
    JoinType,
    LimitClause,
    Literal,
    OperatorType,
    OrderByClause,
    Query,
    QueryParser,
    QueryType,
    SelectClause,
    UnaryExpression,
    WhereClause,
    aggregate,
    binary_op,
    column,
    function,
    literal,
    parse_query,
    query_to_dict,
    query_to_string,
    unary_op,
)
from .base import (
    BoundingBoxMixin,
    EdgeContainerMixin,
    FaceContainerMixin,
    ShellContainerMixin,
    SolidContainerMixin,
    TopologyUtils,
    TriangulatorMixin,
    VertexContainerMixin,
    WireContainerMixin,
)

# Batch processing
from .batch.render_multiview import (
    BatchProcessor,
    MultiViewRenderer,
    RenderSettings,
    ViewAngle,
    create_comparison_grid,
    create_documentation_images,
    render_animation_frames,
)
from .comparison import (
    ComparisonLevel,
    ShapeFingerprint,
    compute_shape_hash,
    shape_similarity,
    shapes_equal,
)
from .compound import Compound
from .constraints import Constraint, ConstraintType
from .context import PyOCCContext, PyOCCContextManager
from .display_data import DisplayEdge, DisplayFace, DisplayMaterial, DisplayShape, DisplayVertex
from .edge import Edge

# Analysis and utilities
from .edge_data_extractor import EdgeDataExtractor
from .entity_mapper import EntityMapper
from .face import Face

# Geometry utilities
from .geometry import ArcLengthParamFinder, Box, Interval

# Graph analysis
from .graph import FaceAdjacencyGraph, TopologyGraph, VertexAdjacencyGraph

# I/O operations
from .io import load_brep, load_iges, load_step, load_stl, save_brep, save_iges, save_step, save_stl
from .jupyter_viewer import JupyterViewer

# Parametric design classes
from .plane import Plane

# Core shape classes
from .shape import Shape
from .shell import Shell
from .sketch import Sketch
from .solid import Solid

# Grid and mesh utilities
from .uvgrid import (
    UniformGrid,
    sample_edge_uniformly,
    sample_face_uniformly,
    ugrid,
    uvgrid,
    uvgrid_normals,
    uvgrid_points,
)
from .vertex import Vertex

# Visualization
from .viewer import OffscreenRenderer, Viewer, create_viewer, display_shape
from .wire import Wire

__all__ = [
    # Core shapes
    "Shape",
    "Vertex",
    "Edge",
    "Wire",
    "Face",
    "Shell",
    "Solid",
    "Compound",
    # Parametric design
    "Plane",
    "Sketch",
    "Constraint",
    "ConstraintType",
    # Analysis and utilities
    "EdgeDataExtractor",
    "EntityMapper",
    "ComparisonLevel",
    "ShapeFingerprint",
    "Edge",
    "compute_shape_hash",
    "shapes_equal",
    "shape_similarity",
    "DisplayShape",
    "DisplayMaterial",
    "DisplayVertex",
    "DisplayEdge",
    "DisplayFace",
    "TopologyUtils",
    "VertexContainerMixin",
    "EdgeContainerMixin",
    "FaceContainerMixin",
    "WireContainerMixin",
    "ShellContainerMixin",
    "SolidContainerMixin",
    "BoundingBoxMixin",
    "TriangulatorMixin",
    # I/O operations
    "save_step",
    "load_step",
    "save_stl",
    "load_stl",
    "save_brep",
    "load_brep",
    "save_iges",
    "load_iges",
    # Visualization
    "Viewer",
    "OffscreenRenderer",
    "create_viewer",
    "display_shape",
    "JupyterViewer",
    # Grid and mesh utilities
    "uvgrid",
    "ugrid",
    "uvgrid_points",
    "uvgrid_normals",
    "UniformGrid",
    "sample_face_uniformly",
    "sample_edge_uniformly",
    # Graph analysis
    "TopologyGraph",
    "FaceAdjacencyGraph",
    "VertexAdjacencyGraph",
    # Geometry utilities
    "Interval",
    "Box",
    "ArcLengthParamFinder",
    # AST and query parsing
    "Query",
    "QueryType",
    "Expression",
    "Literal",
    "ColumnReference",
    "BinaryExpression",
    "UnaryExpression",
    "FunctionCall",
    "AggregationExpression",
    "SelectClause",
    "FromClause",
    "JoinClause",
    "WhereClause",
    "GroupByClause",
    "HavingClause",
    "OrderByClause",
    "LimitClause",
    "OperatorType",
    "AggregationType",
    "JoinType",
    "QueryParser",
    "parse_query",
    "query_to_dict",
    "query_to_string",
    "literal",
    "column",
    "function",
    "aggregate",
    "binary_op",
    "unary_op",
    # Analysis modules
    "SectionResult",
    "SectionType",
    "create_planar_section",
    "analyze_section_properties",
    "create_multiple_sections",
    "find_section_at_point",
    "section_along_curve",
    # Batch processing
    "MultiViewRenderer",
    "RenderSettings",
    "ViewAngle",
    "BatchProcessor",
    "create_documentation_images",
    "create_comparison_grid",
    "render_animation_frames",
    # Context
    "PyOCCContext",
    "PyOCCContextManager",
]
