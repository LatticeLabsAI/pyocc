"""
Geometry utilities for pyocc.

This package provides geometric utility classes and functions for working with
curves, surfaces, intervals, triangular meshes, and other geometric data.
"""

from .interval import Interval
from .box import Box
from .arc_length_param_finder import ArcLengthParamFinder
from . import tri_utils
from . import geom_utils
from .tri_utils import (
    write_obj, read_obj, write_ply,
    compute_triangle_normals, compute_vertex_normals,
    compute_triangle_areas, validate_mesh, remove_duplicate_vertices
)

__all__ = [
    'Interval',
    'Box',
    'ArcLengthParamFinder',
    'write_obj',
    'read_obj',
    'write_ply',
    'compute_triangle_normals',
    'compute_vertex_normals',
    'compute_triangle_areas',
    'validate_mesh',
    'remove_duplicate_vertices'
]