"""
Display data extraction for pyocc shapes.

This module provides functionality to extract display data from pyocc shapes
for use with external viewers and renderers. It extracts geometric information
in a format suitable for visualization systems.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.Precision import precision_Confusion
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer

from .geometry.geom_utils import gp_to_numpy


@dataclass
class DisplayVertex:
    """Represents a vertex for display purposes."""

    position: np.ndarray
    index: int


@dataclass
class DisplayEdge:
    """Represents an edge for display purposes."""

    vertices: List[int]  # Indices into vertex list
    points: np.ndarray  # Polyline points along edge
    is_seam: bool = False
    is_boundary: bool = False


@dataclass
class DisplayFace:
    """Represents a face for display purposes."""

    vertices: np.ndarray  # Vertex coordinates (Nx3)
    triangles: np.ndarray  # Triangle indices (Mx3)
    normals: np.ndarray  # Vertex normals (Nx3)
    uv_coords: np.ndarray  # UV coordinates (Nx2)
    face_normal: np.ndarray  # Face normal
    area: float
    surface_type: str


@dataclass
class DisplayMaterial:
    """Material properties for display."""

    color: np.ndarray = field(default_factory=lambda: np.array([0.7, 0.7, 0.7]))  # RGB
    transparency: float = 0.0
    shininess: float = 0.3
    specular: np.ndarray = field(default_factory=lambda: np.array([0.2, 0.2, 0.2]))
    ambient: np.ndarray = field(default_factory=lambda: np.array([0.2, 0.2, 0.2]))


@dataclass
class DisplayShape:
    """Complete display representation of a shape."""

    vertices: List[DisplayVertex]
    edges: List[DisplayEdge]
    faces: List[DisplayFace]
    material: DisplayMaterial
    bounding_box: np.ndarray  # 2x3 array: [min_point, max_point]
    shape_type: str


class DisplayDataExtractor:
    """
    Extracts display data from pyocc shapes for external rendering.

    This class converts pyocc geometric shapes into display-ready data
    structures that can be consumed by various visualization systems.
    """

    def __init__(self, linear_deflection: float = 0.1, angular_deflection: float = 0.1):
        """
        Initialize the display data extractor.

        Args:
            linear_deflection: Linear deflection for tessellation
            angular_deflection: Angular deflection for tessellation
        """
        self.linear_deflection = linear_deflection
        self.angular_deflection = angular_deflection

    def extract_shape_data(self, shape, material: Optional[DisplayMaterial] = None) -> DisplayShape:
        """
        Extract complete display data from a pyocc shape.

        Args:
            shape: pyocc shape object
            material: Optional material properties

        Returns:
            DisplayShape with all display data
        """
        if material is None:
            material = DisplayMaterial()

        # Ensure the shape is tessellated
        self._tessellate_shape(shape)

        # Extract geometric data
        vertices = self._extract_vertices(shape)
        edges = self._extract_edges(shape, vertices)
        faces = self._extract_faces(shape)

        # Compute bounding box
        bbox = self._compute_bounding_box(shape)

        return DisplayShape(
            vertices=vertices,
            edges=edges,
            faces=faces,
            material=material,
            bounding_box=bbox,
            shape_type=self._get_shape_type(shape),
        )

    def extract_mesh_data(self, shape) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract triangular mesh data from a shape.

        Args:
            shape: pyocc shape object

        Returns:
            Tuple of (vertices, triangles, normals)
        """
        self._tessellate_shape(shape)

        all_vertices = []
        all_triangles = []
        all_normals = []
        vertex_offset = 0

        # Iterate through all faces
        face_explorer = TopExp_Explorer(shape.topods_shape(), TopAbs_FACE)
        while face_explorer.More():
            face = face_explorer.Current()

            # Get triangulation
            location = face.Location()
            triangulation = BRep_Tool.Triangulation(face, location)

            if triangulation:
                # Extract vertices
                face_vertices = []
                for i in range(1, triangulation.NbNodes() + 1):
                    node = triangulation.Node(i)
                    if not location.IsIdentity():
                        node = node.Transformed(location.Transformation())
                    face_vertices.append(gp_to_numpy(node))

                face_vertices = np.array(face_vertices)
                all_vertices.append(face_vertices)

                # Extract triangles
                face_triangles = []
                for i in range(1, triangulation.NbTriangles() + 1):
                    triangle = triangulation.Triangle(i)
                    n1, n2, n3 = triangle.Value(1), triangle.Value(2), triangle.Value(3)

                    # Adjust for face orientation
                    if face.Orientation() == TopAbs_REVERSED:
                        face_triangles.append(
                            [n1 - 1 + vertex_offset, n3 - 1 + vertex_offset, n2 - 1 + vertex_offset]
                        )
                    else:
                        face_triangles.append(
                            [n1 - 1 + vertex_offset, n2 - 1 + vertex_offset, n3 - 1 + vertex_offset]
                        )

                face_triangles = np.array(face_triangles)
                all_triangles.append(face_triangles)

                # Compute normals for this face's vertices
                face_normals = self._compute_vertex_normals(
                    face_vertices, face_triangles - vertex_offset
                )
                all_normals.append(face_normals)

                vertex_offset += len(face_vertices)

            face_explorer.Next()

        # Combine all data
        if all_vertices:
            vertices = np.vstack(all_vertices)
            triangles = np.vstack(all_triangles)
            normals = np.vstack(all_normals)
        else:
            vertices = np.empty((0, 3))
            triangles = np.empty((0, 3), dtype=int)
            normals = np.empty((0, 3))

        return vertices, triangles, normals

    def extract_wireframe_data(self, shape) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract wireframe data from a shape.

        Args:
            shape: pyocc shape object

        Returns:
            Tuple of (points, lines) where lines contains pairs of point indices
        """
        all_points = []
        all_lines = []
        point_index = 0

        # Iterate through all edges
        edge_explorer = TopExp_Explorer(shape.topods_shape(), TopAbs_EDGE)
        while edge_explorer.More():
            edge = edge_explorer.Current()

            # Get edge polyline
            try:
                from pyocc.edge import Edge

                edge_obj = Edge(edge)
                points = edge_obj.get_polyline(self.linear_deflection)

                if len(points) > 1:
                    all_points.extend(points)

                    # Create line segments
                    for i in range(len(points) - 1):
                        all_lines.append([point_index + i, point_index + i + 1])

                    point_index += len(points)

            except Exception:
                # Fallback to simple start/end points
                try:
                    vertices = []
                    vertex_explorer = TopExp_Explorer(edge, TopAbs_VERTEX)
                    while vertex_explorer.More():
                        vertex = vertex_explorer.Current()
                        point = BRep_Tool.Pnt(vertex)
                        vertices.append(gp_to_numpy(point))
                        vertex_explorer.Next()

                    if len(vertices) == 2:
                        all_points.extend(vertices)
                        all_lines.append([point_index, point_index + 1])
                        point_index += 2

                except Exception:
                    pass

            edge_explorer.Next()

        if all_points:
            points = np.array(all_points)
            lines = np.array(all_lines)
        else:
            points = np.empty((0, 3))
            lines = np.empty((0, 2), dtype=int)

        return points, lines

    def extract_point_data(self, shape) -> np.ndarray:
        """
        Extract point data from a shape (vertices only).

        Args:
            shape: pyocc shape object

        Returns:
            Array of vertex positions
        """
        points = []

        # Iterate through all vertices
        vertex_explorer = TopExp_Explorer(shape.topods_shape(), TopAbs_VERTEX)
        while vertex_explorer.More():
            vertex = vertex_explorer.Current()
            point = BRep_Tool.Pnt(vertex)
            points.append(gp_to_numpy(point))
            vertex_explorer.Next()

        return np.array(points) if points else np.empty((0, 3))

    def extract_face_data(self, shape) -> List[DisplayFace]:
        """
        Extract detailed face data from a shape.

        Args:
            shape: pyocc shape object

        Returns:
            List of DisplayFace objects
        """
        self._tessellate_shape(shape)
        return self._extract_faces(shape)

    def _tessellate_shape(self, shape):
        """Tessellate a shape for display."""
        try:
            mesh = BRepMesh_IncrementalMesh(
                shape.topods_shape(), self.linear_deflection, False, self.angular_deflection
            )
            mesh.Perform()
        except Exception:
            # Fallback with default parameters
            try:
                mesh = BRepMesh_IncrementalMesh(shape.topods_shape(), 0.1)
                mesh.Perform()
            except Exception:
                pass

    def _extract_vertices(self, shape) -> List[DisplayVertex]:
        """Extract vertex data from a shape."""
        vertices = []
        index = 0

        vertex_explorer = TopExp_Explorer(shape.topods_shape(), TopAbs_VERTEX)
        while vertex_explorer.More():
            vertex = vertex_explorer.Current()
            point = BRep_Tool.Pnt(vertex)
            position = gp_to_numpy(point)

            vertices.append(DisplayVertex(position=position, index=index))
            index += 1
            vertex_explorer.Next()

        return vertices

    def _extract_edges(self, shape, vertices: List[DisplayVertex]) -> List[DisplayEdge]:
        """Extract edge data from a shape."""
        edges = []

        edge_explorer = TopExp_Explorer(shape.topods_shape(), TopAbs_EDGE)
        while edge_explorer.More():
            edge = edge_explorer.Current()

            # Get edge vertices
            edge_vertices = []
            vertex_explorer = TopExp_Explorer(edge, TopAbs_VERTEX)
            while vertex_explorer.More():
                vertex = vertex_explorer.Current()
                point = BRep_Tool.Pnt(vertex)
                position = gp_to_numpy(point)

                # Find matching vertex index
                for i, v in enumerate(vertices):
                    if np.allclose(v.position, position, atol=precision_Confusion()):
                        edge_vertices.append(i)
                        break

                vertex_explorer.Next()

            # Get edge polyline
            try:
                from pyocc.edge import Edge

                edge_obj = Edge(edge)
                points = edge_obj.get_polyline(self.linear_deflection)
                points_array = np.array(points)
            except Exception:
                # Fallback to simple line
                if len(edge_vertices) >= 2:
                    points_array = np.array(
                        [vertices[edge_vertices[0]].position, vertices[edge_vertices[1]].position]
                    )
                else:
                    points_array = np.empty((0, 3))

            edges.append(
                DisplayEdge(
                    vertices=edge_vertices,
                    points=points_array,
                    is_seam=False,  # Could be enhanced to detect seams
                    is_boundary=True,  # Could be enhanced to detect boundary vs internal
                )
            )

            edge_explorer.Next()

        return edges

    def _extract_faces(self, shape) -> List[DisplayFace]:
        """Extract face data from a shape."""
        faces = []

        face_explorer = TopExp_Explorer(shape.topods_shape(), TopAbs_FACE)
        while face_explorer.More():
            face = face_explorer.Current()

            # Get triangulation
            location = face.Location()
            triangulation = BRep_Tool.Triangulation(face, location)

            if triangulation:
                # Extract vertices
                vertices = []
                uv_coords = []

                for i in range(1, triangulation.NbNodes() + 1):
                    node = triangulation.Node(i)
                    if not location.IsIdentity():
                        node = node.Transformed(location.Transformation())
                    vertices.append(gp_to_numpy(node))

                    # Get UV coordinates if available
                    if triangulation.HasUVNodes():
                        uv = triangulation.UVNode(i)
                        uv_coords.append([uv.X(), uv.Y()])
                    else:
                        uv_coords.append([0.0, 0.0])

                vertices = np.array(vertices)
                uv_coords = np.array(uv_coords)

                # Extract triangles
                triangles = []
                for i in range(1, triangulation.NbTriangles() + 1):
                    triangle = triangulation.Triangle(i)
                    n1, n2, n3 = triangle.Value(1), triangle.Value(2), triangle.Value(3)

                    # Adjust for face orientation
                    if face.Orientation() == TopAbs_REVERSED:
                        triangles.append([n1 - 1, n3 - 1, n2 - 1])
                    else:
                        triangles.append([n1 - 1, n2 - 1, n3 - 1])

                triangles = np.array(triangles)

                # Compute normals
                normals = self._compute_vertex_normals(vertices, triangles)

                # Compute face normal and area
                face_normal, area = self._compute_face_properties(vertices, triangles)

                # Get surface type
                surface_type = self._get_surface_type(face)

                faces.append(
                    DisplayFace(
                        vertices=vertices,
                        triangles=triangles,
                        normals=normals,
                        uv_coords=uv_coords,
                        face_normal=face_normal,
                        area=area,
                        surface_type=surface_type,
                    )
                )

            face_explorer.Next()

        return faces

    def _compute_face_normals(self, vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """Compute face normals for triangles."""
        if len(triangles) == 0:
            return np.empty((0, 3))

        # Get triangle vertices
        v0 = vertices[triangles[:, 0]]
        v1 = vertices[triangles[:, 1]]
        v2 = vertices[triangles[:, 2]]

        # Compute normals
        normals = np.cross(v1 - v0, v2 - v0)

        # Normalize
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths = np.where(lengths > 0, lengths, 1.0)
        normals = normals / lengths

        return normals

    def _compute_vertex_normals(self, vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """Compute vertex normals by averaging adjacent face normals."""
        if len(vertices) == 0:
            return np.empty((0, 3))

        vertex_normals = np.zeros_like(vertices)

        if len(triangles) > 0:
            # Compute face normals
            face_normals = self._compute_face_normals(vertices, triangles)

            # Accumulate face normals at vertices
            for i, triangle in enumerate(triangles):
                vertex_normals[triangle[0]] += face_normals[i]
                vertex_normals[triangle[1]] += face_normals[i]
                vertex_normals[triangle[2]] += face_normals[i]

        # Normalize
        lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        lengths = np.where(lengths > 0, lengths, 1.0)
        vertex_normals = vertex_normals / lengths

        return vertex_normals

    def _compute_face_properties(
        self, vertices: np.ndarray, triangles: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Compute face normal and area."""
        if len(triangles) == 0:
            return np.array([0.0, 0.0, 1.0]), 0.0

        # Compute face normals and areas
        face_normals = self._compute_face_normals(vertices, triangles)

        # Compute triangle areas
        v0 = vertices[triangles[:, 0]]
        v1 = vertices[triangles[:, 1]]
        v2 = vertices[triangles[:, 2]]

        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)

        # Weighted average normal
        total_area = np.sum(areas)
        if total_area > 0:
            weighted_normal = np.sum(face_normals * areas[:, np.newaxis], axis=0)
            weighted_normal = weighted_normal / np.linalg.norm(weighted_normal)
        else:
            weighted_normal = np.array([0.0, 0.0, 1.0])

        return weighted_normal, total_area

    def _compute_bounding_box(self, shape) -> np.ndarray:
        """Compute bounding box of a shape."""
        try:
            bbox = shape.box()
            return np.array([bbox.min, bbox.max])
        except Exception:
            # Fallback to vertex-based bounding box
            vertices = self.extract_point_data(shape)
            if len(vertices) > 0:
                return np.array([np.min(vertices, axis=0), np.max(vertices, axis=0)])
            else:
                return np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

    def _get_shape_type(self, shape) -> str:
        """Get the type of a shape."""
        try:
            return shape.__class__.__name__.lower()
        except Exception:
            return "unknown"

    def _get_surface_type(self, face) -> str:
        """Get the surface type of a face."""
        try:
            from pyocc.face import Face

            face_obj = Face(face)
            return face_obj.surface_type()
        except Exception:
            return "unknown"


def create_color_array(color: Union[str, tuple, list, np.ndarray]) -> np.ndarray:
    """
    Create a color array from various input formats.

    Args:
        color: Color specification (string, RGB tuple/list/array)

    Returns:
        RGB color array
    """
    if isinstance(color, str):
        # Named colors
        color_map = {
            "red": [1.0, 0.0, 0.0],
            "green": [0.0, 1.0, 0.0],
            "blue": [0.0, 0.0, 1.0],
            "yellow": [1.0, 1.0, 0.0],
            "magenta": [1.0, 0.0, 1.0],
            "cyan": [0.0, 1.0, 1.0],
            "white": [1.0, 1.0, 1.0],
            "black": [0.0, 0.0, 0.0],
            "gray": [0.5, 0.5, 0.5],
            "orange": [1.0, 0.5, 0.0],
            "purple": [0.5, 0.0, 0.5],
        }
        return np.array(color_map.get(color.lower(), [0.7, 0.7, 0.7]))

    elif isinstance(color, (tuple, list, np.ndarray)):
        color_array = np.array(color)
        if len(color_array) >= 3:
            return color_array[:3]
        else:
            return np.array([0.7, 0.7, 0.7])

    else:
        return np.array([0.7, 0.7, 0.7])


def create_material(color=None, transparency=0.0, shininess=0.3) -> DisplayMaterial:
    """
    Create a display material with specified properties.

    Args:
        color: Color specification
        transparency: Transparency value (0.0 = opaque, 1.0 = transparent)
        shininess: Shininess value (0.0 = matte, 1.0 = shiny)

    Returns:
        DisplayMaterial object
    """
    if color is None:
        color = [0.7, 0.7, 0.7]

    color_array = create_color_array(color)

    return DisplayMaterial(
        color=color_array,
        transparency=transparency,
        shininess=shininess,
        specular=color_array * 0.3,
        ambient=color_array * 0.3,
    )


def get_shape_display_data(
    shape,
    color=None,
    transparency=0.0,
    include_normals=False,
    include_colors=False,
    include_texture_coords=False,
    deflection=None,
    angular_deflection=None,
):
    """
    Extract display data from a shape.

    Args:
        shape: pyocc shape object
        color: Color specification (string, RGB tuple/list/array)
        transparency: Transparency value (0.0 = opaque, 1.0 = transparent)
        include_normals: Whether to include normal vectors
        include_colors: Whether to include color data per vertex
        include_texture_coords: Whether to include texture coordinates
        deflection: Linear deflection for tessellation
        angular_deflection: Angular deflection for tessellation

    Returns:
        Dictionary with display data (vertices, triangles, etc.)
    """
    # Create extractor with specified deflection values
    extractor = DisplayDataExtractor(
        linear_deflection=deflection if deflection is not None else 0.1,
        angular_deflection=angular_deflection if angular_deflection is not None else 0.1,
    )

    # Create material if color is provided
    if color is not None:
        create_material(color, transparency)

    # Extract mesh data
    vertices, triangles, normals = extractor.extract_mesh_data(shape)

    # Build result dictionary
    result = {"vertices": vertices, "triangles": triangles}

    # Add optional data
    if include_normals:
        result["normals"] = normals

    if include_colors:
        if color is not None:
            result["colors"] = np.tile(create_color_array(color), (len(vertices), 1))
        else:
            result["colors"] = np.tile(np.array([0.7, 0.7, 0.7]), (len(vertices), 1))

    if include_texture_coords:
        # Just provide default UV coordinates
        result["texture_coords"] = np.zeros((len(vertices), 2))

    if color is not None and not include_colors:
        result["color"] = create_color_array(color)

    if transparency > 0:
        result["transparency"] = transparency

    return result


def get_face_display_data(face, color=None, transparency=0.0, include_normals=False):
    """
    Extract display data from a face.

    Args:
        face: pyocc face object
        color: Color specification
        transparency: Transparency value
        include_normals: Whether to include normal vectors

    Returns:
        Dictionary with display data
    """
    # For a single face, we can use the same function as for shapes
    return get_shape_display_data(face, color, transparency, include_normals)


def get_edge_display_data(edge, color=None, transparency=0.0, num_points=20):
    """
    Extract display data from an edge.

    Args:
        edge: pyocc edge object
        color: Color specification
        transparency: Transparency value
        num_points: Number of points to sample along the edge

    Returns:
        Dictionary with display data
    """
    extractor = DisplayDataExtractor()

    try:
        from pyocc.edge import Edge

        edge_obj = Edge(edge.topods_shape() if hasattr(edge, "topods_shape") else edge)
        points = edge_obj.get_polyline(deflection=0.1, num_points=num_points)
        points = np.array(points)
    except Exception:
        # Fallback to extract_wireframe_data for the edge
        points, _ = extractor.extract_wireframe_data(edge)

    result = {
        "vertices": points,
        "points": points,  # Include both 'vertices' and 'points' keys for compatibility
    }

    if color is not None:
        result["color"] = create_color_array(color)

    if transparency > 0:
        result["transparency"] = transparency

    return result


def extract_triangulation_data(shape):
    """
    Extract triangulation data from a shape.

    Args:
        shape: pyocc shape object

    Returns:
        Dictionary with 'vertices' and 'triangles' keys
    """
    extractor = DisplayDataExtractor()
    vertices, triangles, _ = extractor.extract_mesh_data(shape)
    return {"vertices": vertices, "triangles": triangles}


def extract_wireframe_data(shape, linear_deflection=0.1, angular_deflection=0.1):
    """
    Extract wireframe data from a shape.

    Args:
        shape: pyocc shape object
        linear_deflection: Linear deflection for tessellation
        angular_deflection: Angular deflection for tessellation

    Returns:
        Dictionary with 'points' and 'lines' keys
    """
    extractor = DisplayDataExtractor(linear_deflection, angular_deflection)
    points, lines = extractor.extract_wireframe_data(shape)
    return {"points": points, "lines": lines}


def compute_vertex_normals(vertices, triangles):
    """
    Compute vertex normals from triangle mesh.

    Args:
        vertices: Array of vertex coordinates (Nx3)
        triangles: Array of triangle indices (Mx3)

    Returns:
        Array of vertex normals (Nx3)
    """
    # Create a temporary extractor to use its method
    extractor = DisplayDataExtractor()
    return extractor._compute_vertex_normals(vertices, triangles)
