"""
Geometry utilities for pyocc.

This package provides geometric utility classes and functions for working with
curves, surfaces, intervals, triangular meshes, and other geometric data.
"""

from . import geom_utils, tri_utils
from .arc_length_param_finder import ArcLengthParamFinder
from .box import Box
from .interval import Interval
from .tri_utils import (
    compute_triangle_areas,
    compute_triangle_normals,
    compute_vertex_normals,
    read_obj,
    remove_duplicate_vertices,
    validate_mesh,
    write_obj,
    write_ply,
)

__all__ = [
    "Interval",
    "Box",
    "ArcLengthParamFinder",
    "tri_utils",
    "geom_utils",
    "write_obj",
    "read_obj",
    "write_ply",
    "compute_triangle_normals",
    "compute_vertex_normals",
    "compute_triangle_areas",
    "validate_mesh",
    "remove_duplicate_vertices",
]
