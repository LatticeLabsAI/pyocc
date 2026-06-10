"""
Shell implementation for pyocc.

This module provides the Shell class which represents a connected set of faces.
"""

import numpy as np
import logging
from OCC.Core.TopoDS import TopoDS_Shell
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepCheck import BRepCheck_Shell

from .base import (
    EdgeContainerMixin,
    VertexContainerMixin,
    WireContainerMixin,
    FaceContainerMixin,
    SurfacePropertiesMixin,
    BoundingBoxMixin,
)


class Shell(
    EdgeContainerMixin,
    VertexContainerMixin,
    WireContainerMixin,
    FaceContainerMixin,
    SurfacePropertiesMixin,
    BoundingBoxMixin,
):
    """
    A shell representing a connected set of faces.

    This class wraps an OCC TopoDS_Shell and provides methods for
    working with shells, including accessing their geometry and topology.
    """

    @staticmethod
    def make_from_faces(faces):
        """
        Create a shell from a list of connected faces.

        Args:
            faces: List of Face objects that form a connected set

        Returns:
            Shell object or None if creation fails
        """
        from OCC.Core.TopoDS import TopoDS_Shell
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.BRepCheck import BRepCheck_Shell, BRepCheck_NoError

        # Create an empty shell
        shell = TopoDS_Shell()
        builder = BRep_Builder()
        builder.MakeShell(shell)

        # Add faces to the shell
        for face in faces:
            builder.Add(shell, face.topods_face())

        # Validate the shell
        check = BRepCheck_Shell(shell)
        if check.Closed() != BRepCheck_NoError:
            logging.warning("Created shell is not closed")

        return Shell(shell)

    def __init__(self, topods_shell):
        """
        Initialize a Shell from an OCC shell.

        Args:
            topods_shell: OCC TopoDS_Shell
        """
        if not isinstance(topods_shell, TopoDS_Shell):
            raise TypeError("Expected TopoDS_Shell")

        self._shape = topods_shell

    def topods_shape(self):
        """
        Get the underlying OCC shape object.

        Returns:
            OCC TopoDS_Shape
        """
        return self._shape

    def topods_shell(self):
        """
        Get the underlying OCC shell object.

        Returns:
            OCC TopoDS_Shell
        """
        return self._shape

    def is_closed(self):
        """
        Check if the shell is closed (watertight).

        Returns:
            True if the shell is closed
        """
        # Use BRepCheck_Shell to check if closed
        checker = BRepCheck_Shell(self.topods_shell())
        return checker.Closed() == 0  # 0 means no error, i.e., closed

    def is_manifold(self):
        """
        Check if the shell is manifold.

        A manifold shell has at most two faces connected to each edge.

        Returns:
            True if the shell is manifold
        """
        # Count how many faces are connected to each edge
        edge_faces = {}

        for face in self.faces():
            for edge in self.edges_from_face(face):
                # Use edge object as the key (relies on proper __eq__ implementation)
                edge_key = edge.topods_edge()
                if edge_key not in edge_faces:
                    edge_faces[edge_key] = 0
                edge_faces[edge_key] += 1

        # Check if any edge has more than 2 connected faces
        for count in edge_faces.values():
            if count > 2:
                return False

        return True

    def find_closest_point_data(self, datum):
        """
        Find closest point on shell to a given 3D point.

        Args:
            datum: Point to find closest point to (numpy array or list)

        Returns:
            Tuple of (closest_point, face, distance)
        """
        # Check all faces to find closest
        min_dist = float("inf")
        closest_point = None
        closest_uv = None
        closest_face = None

        for face in self.faces():
            point, uv, dist = face.find_closest_point_data(datum)
            if dist < min_dist:
                min_dist = dist
                closest_point = point
                closest_uv = uv
                closest_face = face

        if closest_face is None:
            # Fallback
            return np.array(datum), None, 0.0

        return closest_point, closest_face, min_dist

    def __str__(self):
        """String representation of shell."""
        try:
            n_faces = len(list(self.faces()))
            closed = "closed" if self.is_closed() else "open"
            manifold = "manifold" if self.is_manifold() else "non-manifold"
            return f"Shell({n_faces} faces, {closed}, {manifold})"
        except Exception:
            return "Shell(invalid)"
