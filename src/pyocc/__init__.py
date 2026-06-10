"""
Python OpenCASCADE wrapper library.

PyOCC provides a Pythonic, modular interface to the OpenCASCADE geometry kernel.
It wraps the underlying C++ library with a clean, object-oriented API that follows
Python conventions and idioms.

The library is organized around core shape types (Vertex, Edge, Wire, Face, Shell, Solid)
that use mixins to provide reusable functionality across different geometric entities.
"""

__version__ = '0.1.0'

# Core shape classes
from .shape import Shape
from .vertex import Vertex
from .edge import Edge
from .wire import Wire
from .face import Face
from .shell import Shell
from .solid import Solid
from .compound import Compound

# Parametric design classes
from .plane import Plane
from .sketch import Sketch
from .constraints import Constraint, ConstraintType

# Analysis and utilities
from .edge_data_extractor import EdgeDataExtractor
from .entity_mapper import EntityMapper
from .comparison import ComparisonLevel, ShapeFingerprint, compute_shape_hash, shapes_equal, shape_similarity
from .display_data import DisplayShape, DisplayMaterial, DisplayVertex, DisplayEdge, DisplayFace
from .base import (
    TopologyUtils, VertexContainerMixin, EdgeContainerMixin, FaceContainerMixin,
    WireContainerMixin, ShellContainerMixin, SolidContainerMixin,
    BoundingBoxMixin, TriangulatorMixin
)

# I/O operations
from .io import save_step, load_step, save_stl, load_stl, save_brep, load_brep, save_iges, load_iges

# Visualization
from .viewer import Viewer, OffscreenRenderer, create_viewer, display_shape
from .jupyter_viewer import JupyterViewer

# Grid and mesh utilities
from .uvgrid import uvgrid, ugrid, uvgrid_points, uvgrid_normals

# Graph analysis
from .graph import TopologyGraph, FaceAdjacencyGraph, VertexAdjacencyGraph

# Geometry utilities
from .geometry import Interval, Box, ArcLengthParamFinder

# AST and query parsing
from .ast import (
    Query, QueryType, Expression, Literal, ColumnReference, BinaryExpression,
    UnaryExpression, FunctionCall, AggregationExpression, SelectClause,
    FromClause, JoinClause, WhereClause, GroupByClause, HavingClause,
    OrderByClause, LimitClause, OperatorType, AggregationType, JoinType,
    QueryParser, parse_query, query_to_dict, query_to_string,
    literal, column, function, aggregate, binary_op, unary_op
)

# Analysis modules
from .analysis.section import (
    SectionResult, SectionType, create_planar_section, analyze_section_properties,
    create_multiple_sections, find_section_at_point, section_along_curve
)

# Batch processing
from .batch.render_multiview import (
    MultiViewRenderer, RenderSettings, ViewAngle, BatchProcessor,
    create_documentation_images, create_comparison_grid, render_animation_frames
)

from .context import PyOCCContext, PyOCCContextManager

__all__ = [
    # Core shapes
    'Shape', 'Vertex', 'Edge', 'Wire', 'Face', 'Shell', 'Solid', 'Compound',
    
    # Parametric design
    'Plane', 'Sketch', 'Constraint', 'ConstraintType',
    
    # Analysis and utilities
    'EdgeDataExtractor', 'EntityMapper', 'ComparisonLevel', 'ShapeFingerprint',
    'Edge',
    'compute_shape_hash', 'shapes_equal', 'shape_similarity',
    'DisplayShape', 'DisplayMaterial', 'DisplayVertex', 'DisplayEdge', 'DisplayFace',
    'TopologyUtils', 'VertexContainerMixin', 'EdgeContainerMixin', 'FaceContainerMixin',
    'WireContainerMixin', 'ShellContainerMixin', 'SolidContainerMixin',
    'BoundingBoxMixin', 'TriangulatorMixin',
    
    # I/O operations
    'save_step', 'load_step', 'save_stl', 'load_stl', 'save_brep', 'load_brep',
    'save_iges', 'load_iges',
    
    # Visualization
    'Viewer', 'OffscreenRenderer', 'create_viewer', 'display_shape',
    'JupyterViewer',
    
    # Grid and mesh utilities
    'uvgrid', 'ugrid', 'uvgrid_points', 'uvgrid_normals',
    
    # Graph analysis
    'TopologyGraph', 'FaceAdjacencyGraph', 'VertexAdjacencyGraph',
    
    # Geometry utilities
    'Interval', 'Box', 'ArcLengthParamFinder',
    
    # AST and query parsing
    'Query', 'QueryType', 'Expression', 'Literal', 'ColumnReference', 'BinaryExpression',
    'UnaryExpression', 'FunctionCall', 'AggregationExpression', 'SelectClause',
    'FromClause', 'JoinClause', 'WhereClause', 'GroupByClause', 'HavingClause',
    'OrderByClause', 'LimitClause', 'OperatorType', 'AggregationType', 'JoinType',
    'QueryParser', 'parse_query', 'query_to_dict', 'query_to_string',
    'literal', 'column', 'function', 'aggregate', 'binary_op', 'unary_op',
    
    # Analysis modules
    'SectionResult', 'SectionType', 'create_planar_section', 'analyze_section_properties',
    'create_multiple_sections', 'find_section_at_point', 'section_along_curve',
    
    # Batch processing
    'MultiViewRenderer', 'RenderSettings', 'ViewAngle', 'BatchProcessor',
    'create_documentation_images', 'create_comparison_grid', 'render_animation_frames',
]