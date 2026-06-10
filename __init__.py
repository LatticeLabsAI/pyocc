"""
Python OpenCASCADE (pyocc) module.

This module provides Python bindings for the OpenCASCADE geometry kernel.
"""

import os
import sys
import warnings
from pathlib import Path

# Add the src directory to the Python path
current_dir = Path(__file__).parent.absolute()
src_dir = current_dir / "src"
if src_dir.exists() and str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# Import core classes
try:
    # Import from the src/pyocc directory
    from .src.pyocc.shape import Shape
    from .src.pyocc.vertex import Vertex
    from .src.pyocc.edge import Edge
    from .src.pyocc.wire import Wire
    from .src.pyocc.face import Face
    from .src.pyocc.shell import Shell
    from .src.pyocc.solid import Solid
    from .src.pyocc.compound import Compound
    from .src.pyocc.plane import Plane
    from .src.pyocc.sketch import Sketch
    from .src.pyocc.constraints import Constraint, ConstraintType
    
    # Analysis and utilities
    from .src.pyocc.edge_data_extractor import EdgeDataExtractor
    from .src.pyocc.entity_mapper import EntityMapper
    from .src.pyocc.comparison import ComparisonLevel, ShapeFingerprint, compute_shape_hash, shapes_equal, shape_similarity
    from .src.pyocc.display_data import DisplayShape, DisplayMaterial, DisplayVertex, DisplayEdge, DisplayFace
    from .src.pyocc.base import (
        TopologyUtils, VertexContainerMixin, EdgeContainerMixin, FaceContainerMixin,
        WireContainerMixin, ShellContainerMixin, SolidContainerMixin,
        BoundingBoxMixin, TriangulatorMixin
    )
    
    # I/O operations
    from .src.pyocc.io import save_step, load_step, save_stl, load_stl, save_brep, load_brep, save_iges, load_iges
    
    # Visualization
    from .src.pyocc.viewer import Viewer, OffscreenRenderer, create_viewer, display_shape
    from .src.pyocc.jupyter_viewer import JupyterViewer, JupyterViewerWidget
    
    # Grid and mesh utilities
    from .src.pyocc.uvgrid import uvgrid, ugrid, uvgrid_points, uvgrid_normals
    
    # Graph analysis
    from .src.pyocc.graph import TopologyGraph, FaceAdjacencyGraph, VertexAdjacencyGraph
    
    # Geometry utilities
    from .src.pyocc.geometry import Interval, Box, ArcLengthParamFinder
    
    # Analysis modules
    from .src.pyocc.analysis.section import SectionResult, SectionType, create_planar_section, analyze_section_properties
    
    # Batch processing
    from .src.pyocc.batch.render_multiview import MultiViewRenderer, RenderSettings, ViewAngle, BatchProcessor

    # Re-export the imported classes
    __all__ = [
        'Shape',
        'Edge',
        'Face',
        'Wire',
        'Solid',
        'Vertex',
        'Compound',
        'Shell',
        'Plane',
        'Sketch',
        'Constraint',
        'ConstraintType',
        'EdgeDataExtractor',
        'EntityMapper',
        'ComparisonLevel',
        'ShapeFingerprint',
        'compute_shape_hash',
        'shapes_equal',
        'shape_similarity',
        'DisplayShape',
        'DisplayMaterial',
        'DisplayVertex',
        'DisplayEdge',
        'DisplayFace',
        'TopologyUtils',
        'VertexContainerMixin',
        'EdgeContainerMixin',
        'FaceContainerMixin',
        'WireContainerMixin',
        'ShellContainerMixin',
        'SolidContainerMixin',
        'BoundingBoxMixin',
        'TriangulatorMixin',
        'save_step',
        'load_step',
        'save_stl',
        'load_stl',
        'save_brep',
        'load_brep',
        'save_iges',
        'load_iges',
        'Viewer',
        'OffscreenRenderer',
        'create_viewer',
        'display_shape',
        'JupyterViewer',
        'JupyterViewerWidget',
        'uvgrid',
        'ugrid',
        'uvgrid_points',
        'uvgrid_normals',
        'TopologyGraph',
        'FaceAdjacencyGraph',
        'VertexAdjacencyGraph',
        'Interval',
        'Box',
        'ArcLengthParamFinder',
        'SectionResult',
        'SectionType',
        'create_planar_section',
        'analyze_section_properties',
        'MultiViewRenderer',
        'RenderSettings',
        'ViewAngle',
        'BatchProcessor',
    ]
except Exception as e:
    warnings.warn(f"Error importing pyocc modules: {e}")
    
    # Provide placeholder classes if imports fail
    class Shape:
        def __init__(self, *args, **kwargs):
            pass
             
    class Edge:
        def __init__(self, *args, **kwargs):
            pass
              
    class Face:
        def __init__(self, *args, **kwargs):
            pass
              
    class Wire:
        def __init__(self, *args, **kwargs):
            pass
              
    class Solid:
        def __init__(self, *args, **kwargs):
            pass
              
    class Vertex:
        def __init__(self, *args, **kwargs):
            pass
              
    class Compound:
        def __init__(self, *args, **kwargs):
            pass
              
    class Shell:
        def __init__(self, *args, **kwargs):
            pass
      
    class Plane:
        def __init__(self, *args, **kwargs):
            pass
      
    class Sketch:
        def __init__(self, *args, **kwargs):
            pass
      
    class Constraint:
        def __init__(self, *args, **kwargs):
            pass
      
    class ConstraintType:
        pass
          
    __all__ = [
        'Shape',
        'Edge',
        'Face',
        'Wire',
        'Solid',
        'Vertex',
        'Compound',
        'Shell',
        'Plane',
        'Sketch',
        'Constraint',
        'ConstraintType',
    ] 