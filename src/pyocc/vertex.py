"""
Vertex implementation for pyocc.

This module provides the Vertex class which represents a geometric point in 3D space.
"""

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopoDS import TopoDS_Vertex

from .shape import Shape


class Vertex(Shape):
    """
    A vertex (point) in 3D space.

    This class wraps an OCC TopoDS_Vertex and provides methods for
    accessing the point coordinates and performing operations on vertices.
    """

    @staticmethod
    def make_vertex(point):
        """
        Create a vertex from a 3D point.

        Args:
            point: A numpy array or list [x, y, z] defining the point coordinates

        Returns:
            A new Vertex object
        """
        # Convert to numpy array if not already
        point = np.array(point)

        # Create OCC point
        occ_point = gp_Pnt(float(point[0]), float(point[1]), float(point[2]))

        # Create vertex using BRep_Builder
        builder = BRep_Builder()
        v = TopoDS_Vertex()
        builder.MakeVertex(v, occ_point, 1e-6)  # Use default precision

        return Vertex(v)

    def __init__(self, topods_vertex):
        """
        Initialize a Vertex from an OCC vertex.

        Args:
            topods_vertex: OCC TopoDS_Vertex
        """
        if not isinstance(topods_vertex, TopoDS_Vertex):
            raise TypeError("Expected TopoDS_Vertex")

        self._shape = topods_vertex

    def topods_vertex(self):
        """
        Get the underlying OCC vertex object.

        Returns:
            OCC TopoDS_Vertex
        """
        from OCC.Core.TopoDS import topods

        return topods.Vertex(self._shape)

    def topods_shape(self):
        """
        Get the underlying OCC shape object.

        Returns:
            OCC TopoDS_Shape
        """
        return self._shape

    def point(self):
        """
        Get the 3D coordinates of this vertex.

        Returns:
            numpy array [x, y, z]
        """
        # Use BRep_Tool to get the underlying point
        pnt = BRep_Tool.Pnt(self.topods_vertex())
        return np.array([pnt.X(), pnt.Y(), pnt.Z()])

    def distance(self, other):
        """
        Calculate distance between this vertex and another.

        Args:
            other: Another vertex or a shape

        Returns:
            Distance value
        """
        if isinstance(other, Vertex):
            # Use numpy for point-to-point distance
            return np.linalg.norm(self.point() - other.point())
        else:
            # For other shapes, use OCC's distance calculation
            dist_tool = BRepExtrema_DistShapeShape(self.topods_shape(), other.topods_shape())
            dist_tool.Perform()
            if dist_tool.IsDone():
                return dist_tool.Value()
            else:
                return float("inf")  # Error case

    def __str__(self):
        """String representation of vertex."""
        coords = self.point()
        return f"Vertex({coords[0]:.3f}, {coords[1]:.3f}, {coords[2]:.3f})"

    def find_closest_point_data(self, datum):
        """
        Find closest point on vertex to a given 3D point (trivial for vertex).

        Args:
            datum: Point to find closest point to (numpy array or list)

        Returns:
            Tuple of (point, parameter, distance):
            - point: numpy array [x, y, z] of the vertex location
            - parameter: None (a vertex has no parameter)
            - distance: distance from datum to the vertex point
        """
        point = self.point()
        if point is None or len(point) != 3:
            raise ValueError(f"Vertex point is invalid or not 3D: {point}")
        dist = np.linalg.norm(np.array(datum) - point)
        return point, None, dist
