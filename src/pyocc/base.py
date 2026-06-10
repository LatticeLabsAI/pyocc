# type: ignore
"""
Core mixin classes for the pyocc library.

This module provides the foundational mixin classes that are used to build
shape functionality. Using mixins allows for reusable functionality to be composed
across different shape types.
"""

import logging
from typing import TYPE_CHECKING, Iterator, List, Optional, Tuple

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import (
    TopAbs_COMPOUND,
    TopAbs_COMPSOLID,
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Shape
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

if TYPE_CHECKING:
    from .edge import Edge
    from .face import Face
    from .shell import Shell
    from .solid import Solid
    from .vertex import Vertex
    from .wire import Wire


class TopologyUtils:
    """
    Utility class for topology operations.
    Provides static helper methods for topology iteration and queries.
    """

    @staticmethod
    def get_shapes_of_type(shape: TopoDS_Shape, shape_type) -> List[TopoDS_Shape]:
        """
        Get all sub-shapes of a given type from a shape.

        Args:
            shape: The parent shape to explore
            shape_type: The type of shapes to extract (TopAbs_*)

        Returns:
            List of sub-shapes
        """
        explorer = TopExp_Explorer(shape, shape_type)  # type: ignore
        shapes = []
        while explorer.More():
            shapes.append(explorer.Current())
            explorer.Next()
        return shapes

    @staticmethod
    def explore_faces(shape: TopoDS_Shape) -> List[TopoDS_Shape]:
        """
        Explore all faces in a shape using TopExp_Explorer.

        Args:
            shape: The shape to explore

        Returns:
            List of TopoDS_Face objects
        """
        faces = []
        explorer = TopExp_Explorer(shape, TopAbs_FACE)  # type: ignore
        while explorer.More():
            faces.append(explorer.Current())
            explorer.Next()
        return faces

    @staticmethod
    def explore_edges(shape: TopoDS_Shape) -> List[TopoDS_Shape]:
        """
        Explore all edges in a shape using TopExp_Explorer.

        Args:
            shape: The shape to explore

        Returns:
            List of TopoDS_Edge objects
        """
        edges = []
        explorer = TopExp_Explorer(shape, TopAbs_EDGE)  # type: ignore
        while explorer.More():
            edges.append(explorer.Current())
            explorer.Next()
        return edges

    @staticmethod
    def explore_vertices(shape: TopoDS_Shape) -> List[TopoDS_Shape]:
        """
        Explore all vertices in a shape using TopExp_Explorer.

        Args:
            shape: The shape to explore

        Returns:
            List of TopoDS_Vertex objects
        """
        vertices = []
        explorer = TopExp_Explorer(shape, TopAbs_VERTEX)  # type: ignore
        while explorer.More():
            vertices.append(explorer.Current())
            explorer.Next()
        return vertices

    @staticmethod
    def explore_wires(shape: TopoDS_Shape) -> List[TopoDS_Shape]:
        """
        Explore all wires in a shape using TopExp_Explorer.

        Args:
            shape: The shape to explore

        Returns:
            List of TopoDS_Wire objects
        """
        wires = []
        explorer = TopExp_Explorer(shape, TopAbs_WIRE)  # type: ignore
        while explorer.More():
            wires.append(explorer.Current())
            explorer.Next()
        return wires

    @staticmethod
    def explore_shells(shape: TopoDS_Shape) -> List[TopoDS_Shape]:
        """
        Explore all shells in a shape using TopExp_Explorer.

        Args:
            shape: The shape to explore

        Returns:
            List of TopoDS_Shell objects
        """
        shells = []
        explorer = TopExp_Explorer(shape, TopAbs_SHELL)  # type: ignore
        while explorer.More():
            shells.append(explorer.Current())
            explorer.Next()
        return shells

    @staticmethod
    def explore_solids(shape: TopoDS_Shape) -> List[TopoDS_Shape]:
        """
        Explore all solids in a shape using TopExp_Explorer.

        Args:
            shape: The shape to explore

        Returns:
            List of TopoDS_Solid objects
        """
        solids = []
        explorer = TopExp_Explorer(shape, TopAbs_SOLID)  # type: ignore
        while explorer.More():
            solids.append(explorer.Current())
            explorer.Next()
        return solids

    @staticmethod
    def explore_compounds(shape: TopoDS_Shape) -> List[TopoDS_Shape]:
        """
        Explore all compounds in a shape using TopExp_Explorer.

        Args:
            shape: The shape to explore

        Returns:
            List of TopoDS_Compound objects
        """
        compounds = []
        explorer = TopExp_Explorer(shape, TopAbs_COMPOUND)  # type: ignore
        while explorer.More():
            compounds.append(explorer.Current())
            explorer.Next()
        return compounds

    @staticmethod
    def get_shape_type_constant(shape_type_str: str):
        """
        Get the TopAbs constant for a shape type string.

        Args:
            shape_type_str: String representation of shape type

        Returns:
            TopAbs constant
        """
        type_map = {
            "vertex": TopAbs_VERTEX,
            "edge": TopAbs_EDGE,
            "wire": TopAbs_WIRE,
            "face": TopAbs_FACE,
            "shell": TopAbs_SHELL,
            "solid": TopAbs_SOLID,
            "compound": TopAbs_COMPOUND,
            "compsolid": TopAbs_COMPSOLID,
        }
        return type_map.get(shape_type_str.lower(), TopAbs_FACE)

    class WireExplorer:
        """
        Helper class for exploring wires in an ordered manner.
        """

        def __init__(self, wire):
            """
            Initialize with a wire.

            Args:
                wire: The wire to explore
            """
            self.wire = wire
            # Use OpenCASCADE's BRepTools_WireExplorer for ordered traversal
            from OCC.Core.BRepTools import BRepTools_WireExplorer

            self._explorer = BRepTools_WireExplorer(wire)

        def ordered_edges(self):
            """Get ordered edges from the wire."""
            from OCC.Core.BRepTools import BRepTools_WireExplorer

            edges = []
            explorer = BRepTools_WireExplorer(self.wire)

            while explorer.More():
                edge = explorer.Current()
                edges.append(edge)
                explorer.Next()

            return edges

        def ordered_vertices(self):
            """Get ordered vertices from the wire."""
            from OCC.Core.BRepTools import BRepTools_WireExplorer

            vertices = []
            explorer = BRepTools_WireExplorer(self.wire)

            while explorer.More():
                explorer.Current()
                # Get the current vertex for this edge
                vertex = explorer.CurrentVertex()
                vertices.append(vertex)
                explorer.Next()

            return vertices


# Container Mixins for basic shape access


class VertexContainerMixin:
    """
    Mixin class for shapes that contain vertices.
    Provides methods for accessing and manipulating vertices.

    Classes using this mixin must provide:
    - self.topods_shape(): Method that returns the underlying TopoDS_Shape
    """

    def num_vertices(self) -> int:
        """
        Count the number of vertices in this shape.

        Returns:
            Number of unique vertices
        """
        # Use TopTools_IndexedMapOfShape to count unique vertices
        vertex_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_VERTEX, vertex_map)  # type: ignore
        return vertex_map.Size()

    def vertices(self) -> Iterator["Vertex"]:
        """
        Iterator over all vertices in this shape.

        Returns:
            Iterator of Vertex objects
        """
        # Import inside method to avoid circular imports
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape

        from .vertex import Vertex

        # Use TopTools_IndexedMapOfShape for deduplication
        vertex_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_VERTEX, vertex_map)  # type: ignore

        # Iterate through unique vertices
        for i in range(1, vertex_map.Size() + 1):  # OCC maps are 1-indexed
            yield Vertex(vertex_map.FindKey(i))

    def vertices_from_edge(self, edge) -> List["Vertex"]:
        """
        Get the vertices that bound an edge.

        Args:
            edge: Edge to get vertices from

        Returns:
            List of Vertex objects
        """
        # Import inside method to avoid circular imports

        # Use edge's topological methods to get boundary vertices
        return [edge.start_vertex(), edge.end_vertex()]

    def find_closest_edge_slow(self, datum) -> Optional[Tuple]:
        """
        Find the edge closest to a 3D point using brute force.

        Args:
            datum: Point to find closest edge to (numpy array or list)

        Returns:
            Tuple of (closest_edge, closest_point, parameter, distance)
        """
        min_dist = float("inf")
        closest_edge = None
        closest_point = None
        closest_param = None

        # Convert datum to numpy array
        datum_np = np.array(datum)

        # Search through all edges - this requires the class to have an edges() method
        # which is provided by EdgeContainerMixin
        if hasattr(self, "edges"):
            for edge in self.edges():
                # Find closest point on this edge
                point_data = edge.find_closest_point_data(datum_np)
                if point_data and point_data[2] < min_dist:
                    min_dist = point_data[2]
                    closest_edge = edge
                    closest_point = point_data[0]
                    closest_param = point_data[1]

        if closest_edge is None:
            return None

        return (closest_edge, closest_point, closest_param, min_dist)

    def split_all_closed_edges(self):
        """
        Split all closed edges (e.g., circles) in the shape.

        Returns:
            A new shape with closed edges split into multiple segments
        """
        try:
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
            from OCC.Core.ShapeUpgrade import ShapeUpgrade_ShapeDivideAngle

            # Create a copy of the shape to work on
            copy_maker = BRepBuilderAPI_Copy(self.topods_shape())
            new_shape = copy_maker.Shape()

            # Use ShapeUpgrade to split closed edges
            divider = ShapeUpgrade_ShapeDivideAngle(new_shape)
            divider.SetMaxAngle(3.14159)  # π radians = 180 degrees
            divider.Perform()

            if divider.Status() == 0:  # Success
                result_shape = divider.Result()
                return self.__class__(result_shape)
            else:
                logging.warning("split_all_closed_edges failed, returning original shape")
                return self  # Return original shape on failure

        except Exception as e:
            logging.warning(f"split_all_closed_edges failed with exception: {e}")
            return self  # Return original shape for now


class EdgeContainerMixin:
    """
    Mixin class for shapes that contain edges.
    Provides methods for accessing and manipulating edges.

    Classes using this mixin must provide:
    - self.topods_shape(): Method that returns the underlying TopoDS_Shape
    """

    def num_edges(self) -> int:
        """
        Count the number of edges in this shape.

        Returns:
            Number of unique edges
        """
        # Use TopTools_IndexedMapOfShape to count unique edges
        edge_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_EDGE, edge_map)  # type: ignore
        return edge_map.Size()

    def edges(self) -> Iterator["Edge"]:
        """
        Iterator over all edges in this shape.

        Returns:
            Iterator of Edge objects
        """
        # Import inside method to avoid circular imports
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape

        from .edge import Edge

        # Use TopTools_IndexedMapOfShape for deduplication
        edge_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_EDGE, edge_map)  # type: ignore

        # Iterate through unique edges
        for i in range(1, edge_map.Size() + 1):  # OCC maps are 1-indexed
            yield Edge(edge_map.FindKey(i))

    def vertices_from_edge(self, edge) -> List["Vertex"]:
        """
        Get the vertices that bound an edge.

        Args:
            edge: Edge to get vertices from

        Returns:
            List of Vertex objects
        """
        # Import inside method to avoid circular imports

        # Use edge's topological methods to get boundary vertices
        return [edge.start_vertex(), edge.end_vertex()]

    def find_closest_edge_slow(self, datum) -> Optional[Tuple]:
        """
        Find the edge closest to a 3D point using brute force.

        Args:
            datum: Point to find closest edge to (numpy array or list)

        Returns:
            Tuple of (closest_edge, closest_point, parameter, distance)
        """
        min_dist = float("inf")
        closest_edge = None
        closest_point = None
        closest_param = None

        # Convert datum to numpy array
        datum_np = np.array(datum)

        # Search through all edges
        for edge in self.edges():
            # Find closest point on this edge
            point_data = edge.find_closest_point_data(datum_np)
            if point_data and point_data[2] < min_dist:
                min_dist = point_data[2]
                closest_edge = edge
                closest_point = point_data[0]
                closest_param = point_data[1]

        if closest_edge is None:
            return None

        return (closest_edge, closest_point, closest_param, min_dist)

    def split_all_closed_edges(self):
        """
        Split all closed edges (e.g., circles) in the shape.

        Returns:
            A new shape with closed edges split into multiple segments
        """
        try:
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
            from OCC.Core.ShapeUpgrade import ShapeUpgrade_ShapeDivideAngle

            # Create a copy of the shape to work on
            copy_maker = BRepBuilderAPI_Copy(self.topods_shape())
            new_shape = copy_maker.Shape()

            # Use ShapeUpgrade to split closed edges
            divider = ShapeUpgrade_ShapeDivideAngle(new_shape)
            divider.SetMaxAngle(3.14159)  # π radians = 180 degrees
            divider.Perform()

            if divider.Status() == 0:  # Success
                result_shape = divider.Result()
                return self.__class__(result_shape)
            else:
                logging.warning("split_all_closed_edges failed, returning original shape")
                return self  # Return original shape on failure

        except Exception as e:
            logging.warning(f"split_all_closed_edges failed with exception: {e}")
            return self  # Return original shape for now


class FaceContainerMixin:
    """
    Mixin class for shapes that contain faces.
    Provides methods for accessing and manipulating faces.

    Classes using this mixin must provide:
    - self.topods_shape(): Method that returns the underlying TopoDS_Shape
    """

    def num_faces(self) -> int:
        """
        Count the number of faces in this shape.

        Returns:
            Number of faces
        """
        # Use TopTools_IndexedMapOfShape to count unique faces
        face_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_FACE, face_map)  # type: ignore
        return face_map.Size()

    def faces(self) -> Iterator["Face"]:
        """
        Iterator over all faces in this shape.

        Returns:
            Iterator of Face objects
        """
        # Import inside method to avoid circular imports
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape

        from .face import Face

        # Use TopTools_IndexedMapOfShape for deduplication
        face_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_FACE, face_map)  # type: ignore

        # Iterate through unique faces
        for i in range(1, face_map.Size() + 1):  # OCC maps are 1-indexed
            yield Face(face_map.FindKey(i))

    def vertices_from_face(self, face) -> List["Vertex"]:
        """
        Get all vertices of a face.

        Args:
            face: Face to get vertices from

        Returns:
            List of Vertex objects
        """
        # Return the unique vertices that bound the face. face.vertices() deduplicates
        # via an indexed map, so shared corners are not counted once per incident edge.
        return list(face.vertices())

    def edges_from_face(self, face) -> List["Edge"]:
        """
        Get all edges of a face.

        Args:
            face: Face to get edges from

        Returns:
            List of Edge objects
        """
        # Use face's topological methods to get boundary edges
        return list(face.edges())

    def wires_from_face(self, face) -> List["Wire"]:
        """
        Get all wires of a face.

        Args:
            face: Face to get wires from

        Returns:
            List of Wire objects
        """
        # face.wires() already yields deduplicated pyocc Wire objects, so return them
        # directly (re-wrapping a Wire would fail its TopoDS_Wire type check).
        return list(face.wires())

    def find_closest_face_slow(self, datum) -> Optional[Tuple]:
        """
        Find the face closest to a 3D point using brute force.

        Args:
            datum: Point to find closest face to (numpy array or list)

        Returns:
            Tuple of (closest_face, closest_point, distance)
        """
        min_dist = float("inf")
        closest_face = None
        closest_point = None

        # Convert datum to numpy array
        datum_np = np.array(datum)

        # Search through all faces
        for face in self.faces():
            # Find closest point on this face
            point_data = face.find_closest_point_data(datum_np)
            if point_data and point_data[2] < min_dist:
                min_dist = point_data[2]
                closest_face = face
                closest_point = point_data[0]

        if closest_face is None:
            return None

        return (closest_face, closest_point, min_dist)

    def split_all_closed_faces(self):
        """
        Split all closed faces in the shape.

        Returns:
            A new shape with closed faces split into multiple segments
        """
        try:
            from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
            from OCC.Core.ShapeUpgrade import (
                ShapeUpgrade_ShapeDivideClosedFaces,
            )

            # Create a copy of the shape to work on
            copy_maker = BRepBuilderAPI_Copy(self.topods_shape())
            new_shape = copy_maker.Shape()

            # Use ShapeUpgrade to split closed faces
            divider = ShapeUpgrade_ShapeDivideClosedFaces(new_shape)
            divider.Perform()

            if divider.Status() == 0:  # Success
                result_shape = divider.Result()
                return self.__class__(result_shape)
            else:
                logging.warning("split_all_closed_faces failed, returning original shape")
                return self  # Return original shape on failure

        except Exception as e:
            logging.warning(f"split_all_closed_faces failed with exception: {e}")
            return self  # Return original shape for now


class WireContainerMixin:
    """
    Mixin class for shapes that contain wires.
    Provides methods for accessing and manipulating wires.

    Classes using this mixin must provide:
    - self.topods_shape(): Method that returns the underlying TopoDS_Shape
    """

    def num_wires(self) -> int:
        """
        Count the number of wires in this shape.

        Returns:
            Number of unique wires
        """
        # Use TopTools_IndexedMapOfShape to count unique wires
        wire_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_WIRE, wire_map)  # type: ignore
        return wire_map.Size()

    def wires(self) -> Iterator["Wire"]:
        """
        Iterator over all wires in this shape.

        Returns:
            Iterator of Wire objects
        """
        # Import inside method to avoid circular imports
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape

        from .wire import Wire

        # Use TopTools_IndexedMapOfShape for deduplication
        wire_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_WIRE, wire_map)  # type: ignore

        # Iterate through unique wires
        for i in range(1, wire_map.Size() + 1):  # OCC maps are 1-indexed
            yield Wire(wire_map.FindKey(i))


class ShellContainerMixin:
    """
    Mixin class for shapes that contain shells.
    Provides methods for accessing and manipulating shells.

    Classes using this mixin must provide:
    - self.topods_shape(): Method that returns the underlying TopoDS_Shape
    """

    def num_shells(self) -> int:
        """
        Count the number of shells in this shape.

        Returns:
            Number of unique shells
        """
        # Use TopTools_IndexedMapOfShape to count unique shells
        shell_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_SHELL, shell_map)  # type: ignore
        return shell_map.Size()

    def shells(self) -> Iterator["Shell"]:
        """
        Iterator over all shells in this shape.

        Returns:
            Iterator of Shell objects
        """
        # Import inside method to avoid circular imports
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape

        from .shell import Shell

        # Use TopTools_IndexedMapOfShape for deduplication
        shell_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_SHELL, shell_map)  # type: ignore

        # Iterate through unique shells
        for i in range(1, shell_map.Size() + 1):  # OCC maps are 1-indexed
            yield Shell(shell_map.FindKey(i))


class SolidContainerMixin:
    """
    Mixin class for shapes that contain solids.
    Provides methods for accessing and manipulating solids.

    Classes using this mixin must provide:
    - self.topods_shape(): Method that returns the underlying TopoDS_Shape
    """

    def num_solids(self) -> int:
        """
        Count the number of solids in this shape.

        Returns:
            Number of unique solids
        """
        # Use TopTools_IndexedMapOfShape to count unique solids
        solid_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_SOLID, solid_map)  # type: ignore
        return solid_map.Size()

    def solids(self) -> Iterator["Solid"]:
        """
        Iterator over all solids in this shape.

        Returns:
            Iterator of Solid objects
        """
        # Import inside method to avoid circular imports
        from OCC.Core.TopTools import TopTools_IndexedMapOfShape

        from .solid import Solid

        # Use TopTools_IndexedMapOfShape for deduplication
        solid_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_SOLID, solid_map)  # type: ignore

        # Iterate through unique solids
        for i in range(1, solid_map.Size() + 1):  # OCC maps are 1-indexed
            yield Solid(solid_map.FindKey(i))


# Bottom-up topology iterators


class BottomUpFaceIterator:
    """
    Iterator for finding faces that contain a given edge or vertex.
    """

    def faces_from_edge(self, edge) -> List["Face"]:
        """
        Find all faces that contain a given edge.

        Args:
            edge: Edge to find containing faces for

        Returns:
            List of Face objects
        """
        # Import inside method to avoid circular imports
        from .face import Face

        # Use OpenCASCADE's topology explorer to find faces containing the edge
        explorer = TopExp_Explorer(self.topods_shape(), TopAbs_FACE)  # type: ignore
        containing_faces = []

        while explorer.More():
            face_shape = explorer.Current()
            # Check if this face contains the edge
            face_edges = TopExp_Explorer(face_shape, TopAbs_EDGE)  # type: ignore
            while face_edges.More():
                if face_edges.Current().IsSame(edge.topods_edge()):
                    containing_faces.append(Face(face_shape))
                    break
                face_edges.Next()
            explorer.Next()

        return containing_faces

    def faces_from_vertex(self, vertex) -> List["Face"]:
        """
        Find all faces that contain a given vertex.

        Args:
            vertex: Vertex to find containing faces for

        Returns:
            List of Face objects
        """
        # Import inside method to avoid circular imports
        from .face import Face

        # Use OpenCASCADE's topology explorer to find faces containing the vertex
        explorer = TopExp_Explorer(self.topods_shape(), TopAbs_FACE)  # type: ignore
        containing_faces = []

        while explorer.More():
            face_shape = explorer.Current()
            # Check if this face contains the vertex
            face_vertices = TopExp_Explorer(face_shape, TopAbs_VERTEX)  # type: ignore
            while face_vertices.More():
                if face_vertices.Current().IsSame(vertex.topods_vertex()):
                    containing_faces.append(Face(face_shape))
                    break
                face_vertices.Next()
            explorer.Next()

        return containing_faces

    def edge_continuity(self, edge) -> dict:
        """
        Analyze the continuity of an edge with its adjacent faces.

        Args:
            edge: Edge to analyze

        Returns:
            Dictionary with continuity information
        """
        # Import inside method to avoid circular imports

        # Find faces that contain this edge
        containing_faces = self.faces_from_edge(edge)

        if len(containing_faces) < 2:
            return {"continuity": "boundary", "face_count": len(containing_faces)}

        # Analyze continuity between adjacent faces
        continuity_info = {
            "continuity": "internal",
            "face_count": len(containing_faces),
            "adjacent_faces": containing_faces,
        }

        # Check for sharp edges (discontinuity in surface normals)
        if len(containing_faces) == 2:
            _face1, _face2 = containing_faces[0], containing_faces[1]
            # Compare surface normals at the edge
            # This is a simplified check - in practice you'd need more sophisticated analysis
            continuity_info["sharp_edge"] = True  # Simplified

        return continuity_info


class BottomUpEdgeIterator:
    """
    Iterator for finding edges that contain a given vertex.
    """

    def edges_from_vertex(self, vertex) -> List["Edge"]:
        """
        Find all edges that contain a given vertex.

        Args:
            vertex: Vertex to find containing edges for

        Returns:
            List of Edge objects
        """
        # Import inside method to avoid circular imports
        from .edge import Edge

        # A raw TopExp_Explorer over a solid visits each edge once per adjacent face,
        # so deduplicate the shape's edges via an indexed map before testing them.
        edge_map = TopTools_IndexedMapOfShape()
        topexp.MapShapes(self.topods_shape(), TopAbs_EDGE, edge_map)

        target_vertex = vertex.topods_vertex()
        containing_edges = []

        for i in range(1, edge_map.Size() + 1):
            edge_shape = edge_map.FindKey(i)
            # Check if this edge contains the vertex
            edge_vertices = TopExp_Explorer(edge_shape, TopAbs_VERTEX)  # type: ignore
            while edge_vertices.More():
                if edge_vertices.Current().IsSame(target_vertex):
                    containing_edges.append(Edge(edge_shape))
                    break
                edge_vertices.Next()

        return containing_edges


# Property calculation mixins


class SurfacePropertiesMixin:
    """
    Mixin for calculating surface properties of shapes.
    """

    def area(self, tolerance: float = 1e-7) -> float:
        """
        Calculate the surface area of the shape.

        Args:
            tolerance: Precision for the calculation

        Returns:
            Surface area as float
        """
        props = GProp_GProps()
        brepgprop.SurfaceProperties(self.topods_shape(), props, tolerance)
        return props.Mass()

    def surface_center_of_mass(self, tolerance: float = 1e-7) -> np.ndarray:
        """
        Calculate the center of mass of the surface.

        Args:
            tolerance: Precision for the calculation

        Returns:
            Center of mass as numpy array
        """
        props = GProp_GProps()
        brepgprop.SurfaceProperties(self.topods_shape(), props, tolerance)
        cog = props.CentreOfMass()
        return np.array([cog.X(), cog.Y(), cog.Z()])

    def surface_moment_of_inertia(self, point, direction, tolerance: float = 1e-7) -> float:
        """
        Calculate the moment of inertia about an axis.

        Args:
            point: Point on the axis (numpy array or list)
            direction: Direction vector of the axis (numpy array or list)
            tolerance: Precision for the calculation

        Returns:
            Moment of inertia as float
        """
        props = GProp_GProps()
        brepgprop.SurfaceProperties(self.topods_shape(), props, tolerance)

        # Convert to OCC types
        pt = gp_Pnt(point[0], point[1], point[2])
        dir_vec = gp_Vec(direction[0], direction[1], direction[2])

        # Calculate moment about the axis
        return props.MomentOfInertia(pt, dir_vec)


class VolumePropertiesMixin:
    """
    Mixin for calculating volume properties of shapes.
    """

    def volume(self, tolerance: float = 1e-7) -> float:
        """
        Calculate the volume of the shape.

        Args:
            tolerance: Precision for the calculation

        Returns:
            Volume as float
        """
        props = GProp_GProps()
        brepgprop.VolumeProperties(self.topods_shape(), props, tolerance)
        return props.Mass()

    def center_of_mass(self, tolerance: float = 1e-7) -> np.ndarray:
        """
        Calculate the center of mass of the volume.

        Args:
            tolerance: Precision for the calculation

        Returns:
            Center of mass as numpy array
        """
        props = GProp_GProps()
        brepgprop.VolumeProperties(self.topods_shape(), props, tolerance)
        cog = props.CentreOfMass()
        return np.array([cog.X(), cog.Y(), cog.Z()])

    def moment_of_inertia(self, point, direction, tolerance: float = 1e-7) -> float:
        """
        Calculate the moment of inertia about an axis.

        Args:
            point: Point on the axis (numpy array or list)
            direction: Direction vector of the axis (numpy array or list)
            tolerance: Precision for the calculation

        Returns:
            Moment of inertia as float
        """
        props = GProp_GProps()
        brepgprop.VolumeProperties(self.topods_shape(), props, tolerance)

        # Convert to OCC types
        pt = gp_Pnt(point[0], point[1], point[2])
        dir_vec = gp_Vec(direction[0], direction[1], direction[2])

        # Calculate moment about the axis
        return props.MomentOfInertia(pt, dir_vec)

    def inertia_matrix(self, tolerance: float = 1e-7) -> np.ndarray:
        """
        Calculate the inertia matrix (tensor) for the volume.

        Args:
            tolerance: Precision for the calculation

        Returns:
            3x3 numpy array representing the inertia matrix
        """
        props = GProp_GProps()
        brepgprop.VolumeProperties(self.topods_shape(), props, tolerance)

        # Get the inertia matrix components
        matrix = props.MatrixOfInertia()

        # Convert to numpy array
        inertia = np.zeros((3, 3))
        for i in range(1, 4):  # OCC uses 1-based indexing
            for j in range(1, 4):
                inertia[i - 1, j - 1] = matrix.Value(i, j)

        return inertia

    def principal_moments(self, tolerance: float = 1e-7) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate the principal moments of inertia.

        Args:
            tolerance: Precision for the calculation

        Returns:
            Tuple of (moments, axes) where:
            - moments is a numpy array of the three principal moments
            - axes is a 3x3 numpy array where each column is a principal axis
        """
        from OCC.Core.gp import gp_Mat, gp_Vec

        props = GProp_GProps()
        brepgprop.VolumeProperties(self.topods_shape(), props, tolerance)

        # Get principal properties directly from OCC
        moments = gp_Vec()
        axes = gp_Mat()
        props.PrincipalProperties(moments, axes)

        # Convert to numpy arrays
        moments_array = np.array([moments.X(), moments.Y(), moments.Z()])

        # Convert the matrix to numpy array - each column is a principal axis
        axes_array = np.zeros((3, 3))
        for i in range(1, 4):  # OCC uses 1-based indexing
            col = axes.Column(i)
            axes_array[:, i - 1] = [col.X(), col.Y(), col.Z()]

        return moments_array, axes_array


class BoundingBoxMixin:
    """
    Mixin for computing and working with bounding boxes.
    """

    def box(self):
        """
        Get a fast approximate bounding box.

        Returns:
            Box object representing the bounding box
        """
        from .geometry.box import Box

        # Create OCC bounding box
        bbox = Bnd_Box()
        brepbndlib.Add(self.topods_shape(), bbox)

        # Extract corners
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

        return Box(np.array([xmin, ymin, zmin]), np.array([xmax, ymax, zmax]))

    def exact_box(self, use_shapetolerance: bool = True):
        """
        Get a more accurate bounding box.

        Args:
            use_shapetolerance: Whether to use the shape's tolerance

        Returns:
            Box object representing the exact bounding box
        """
        from .geometry.box import Box

        # Create OCC bounding box
        bbox = Bnd_Box()
        brepbndlib.AddOptimal(self.topods_shape(), bbox, use_shapetolerance)

        # Extract corners
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

        return Box(np.array([xmin, ymin, zmin]), np.array([xmax, ymax, zmax]))

    def scale_to_box(self, box_side: float = 1.0):
        """
        Scale the shape to fit in a cube of the given side length.

        Args:
            box_side: Side length of the target box

        Returns:
            Scaled shape
        """
        # Get the current bounding box
        curr_box = self.box()

        # Calculate the scale factor
        curr_size = curr_box.size()
        max_dim = np.max(curr_size)

        if max_dim <= 0:
            return self

        scale_factor = box_side / max_dim

        # Scale the shape
        return self.scale([scale_factor, scale_factor, scale_factor])

    def scale_to_unit_box(self):
        """
        Scale the shape to fit in a box of side length 2, centered at origin.
        This means the shape will fit in the box [-1,1]³.

        Returns:
            Scaled shape
        """
        # Get the current bounding box
        curr_box = self.box()

        # Calculate the scale factor
        curr_size = curr_box.size()
        max_dim = np.max(curr_size)

        if max_dim <= 0:
            return self

        # Scale to fit in [-1,1]³
        scale_factor = 2.0 / max_dim

        # Get the center of the current box
        center = curr_box.center()

        # First translate to origin, then scale
        centered = self.translate(-center)
        scaled = centered.scale([scale_factor, scale_factor, scale_factor])

        return scaled


class TriangulatorMixin:
    """
    Mixin for generating triangle meshes from shapes.
    """

    def triangulate_all_faces(
        self, linear_deflection: float = 0.1, angular_deflection: float = 0.5
    ):
        """
        Create a triangle mesh of all faces.

        Args:
            linear_deflection: Controls the mesh density (smaller = more triangles)
            angular_deflection: Controls mesh density at curved regions
        """
        # Use OpenCASCADE's incremental mesh builder
        mesh = BRepMesh_IncrementalMesh(
            self.topods_shape(), linear_deflection, False, angular_deflection  # Parallelism
        )
        mesh.Perform()

    def get_triangles(
        self,
        linear_deflection: float = 0.1,
        angular_deflection: float = 0.5,
        return_normals: bool = False,
    ):
        """
        Get triangle mesh representation of the shape.

        Args:
            linear_deflection: Controls the mesh density
            angular_deflection: Controls mesh density at curved regions
            return_normals: Whether to return face normals

        Returns:
            Tuple of (vertices, triangles) or (vertices, triangles, normals)
            - vertices is a numpy array of shape (n, 3)
            - triangles is a numpy array of shape (m, 3) of 0-based vertex indices
            - normals is a numpy array of shape (m, 3) if return_normals is True
        """
        from OCC.Core.TopAbs import TopAbs_FACE
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopoDS import topods

        # First triangulate all faces
        self.triangulate_all_faces(linear_deflection, angular_deflection)

        # Collect all vertices and triangles
        all_vertices = []
        all_triangles = []
        all_normals = []

        # Explore all faces
        explorer = TopExp_Explorer(self.topods_shape(), TopAbs_FACE)  # type: ignore
        vertex_offset = 0

        while explorer.More():
            face_shape = topods.Face(explorer.Current())

            # Get the face's stored triangulation (OCC 7.6+ API). BRep_Tool.Triangulation
            # returns None when the face has no mesh rather than a null handle.
            location = face_shape.Location()
            triangulation = BRep_Tool.Triangulation(face_shape, location)
            if triangulation is None:
                explorer.Next()
                continue

            transform = location.Transformation()
            is_identity = location.IsIdentity()
            num_nodes = triangulation.NbNodes()

            # Add this face's nodes to the global vertex list, applying the face location
            face_vertices = []
            for i in range(1, num_nodes + 1):
                node = triangulation.Node(i)
                if not is_identity:
                    node = node.Transformed(transform)
                coords = [node.X(), node.Y(), node.Z()]
                face_vertices.append(coords)
                all_vertices.append(coords)

            # Add this face's triangles (0-based indices offset into the global vertex list)
            for i in range(1, triangulation.NbTriangles() + 1):
                n1, n2, n3 = triangulation.Triangle(i).Get()
                all_triangles.append(
                    [
                        n1 - 1 + vertex_offset,
                        n2 - 1 + vertex_offset,
                        n3 - 1 + vertex_offset,
                    ]
                )

                # One unit outward normal per triangle, from its corner nodes
                if return_normals:
                    v1 = np.array(face_vertices[n1 - 1])
                    v2 = np.array(face_vertices[n2 - 1])
                    v3 = np.array(face_vertices[n3 - 1])
                    normal = np.cross(v2 - v1, v3 - v1)
                    norm = np.linalg.norm(normal)
                    if norm > 0:
                        normal = normal / norm
                    all_normals.append(normal.tolist())

            vertex_offset += num_nodes
            explorer.Next()

        # Convert to numpy arrays
        vertices_array = np.array(all_vertices)
        triangles_array = np.array(all_triangles)

        if return_normals:
            normals_array = np.array(all_normals)
            return vertices_array, triangles_array, normals_array
        else:
            return vertices_array, triangles_array
