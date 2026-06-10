"""
Mesh utilities for extracting triangular meshes from OpenCASCADE shapes.

This module provides comprehensive utilities for converting OCC geometry into
triangle meshes that can be used by external visualization libraries or for
geometric analysis.
"""

import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX, TopAbs_ShapeEnum
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.Poly import Poly_Triangulation
from OCC.Core.gp import gp_Pnt
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeEdge
from OCC.Core.Geom import Geom_CartesianPoint
from OCC.Core.TopoDS import topods


class MeshExtractionError(Exception):
    """Exception raised during mesh extraction"""
    pass


def extract_mesh_from_shape(shape,
                           linear_deflection: float = 0.1,
                           angular_deflection: float = 0.1,
                           relative: bool = False,
                           return_normals: bool = False,
                           merge_vertices: bool = True) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Extract triangular mesh from an OpenCASCADE shape.

    This is the main function for converting OCC shapes to triangle meshes
    that can be used by external visualization libraries.

    Args:
        shape: OpenCASCADE TopoDS_Shape
        linear_deflection: Maximum linear deviation from geometry (smaller = finer mesh)
        angular_deflection: Maximum angular deviation in radians (smaller = finer mesh)
        relative: If True, deflection is relative to bounding box size
        return_normals: If True, also return face normals
        merge_vertices: If True, merge duplicate vertices

    Returns:
        Tuple of (vertices, faces, normals):
        - vertices: (N, 3) array of vertex coordinates
        - faces: (M, 3) array of triangle vertex indices
        - normals: (M, 3) array of face normals (if return_normals=True)

    Raises:
        MeshExtractionError: If mesh extraction fails
    """
    # Mesh the shape
    mesh = BRepMesh_IncrementalMesh(shape, linear_deflection, relative, angular_deflection, True)
    mesh.Perform()

    if not mesh.IsDone():
        raise MeshExtractionError("Meshing not completed successfully")

    # Extract mesh data
    vertices, faces, face_normals = _extract_mesh_data(shape)

    if len(vertices) == 0:
        raise MeshExtractionError("No mesh data found in shape")

    # Convert to numpy arrays
    vertices = np.array(vertices, dtype=np.float32)
    faces = np.array(faces, dtype=np.int32)

    if merge_vertices:
        vertices, faces = _merge_duplicate_vertices(vertices, faces)

    # Compute normals if requested
    normals = None
    if return_normals:
        if len(face_normals) == len(faces):
            normals = np.array(face_normals, dtype=np.float32)
        else:
            normals = _compute_face_normals(vertices, faces)

    logger.info(f"Extracted mesh: {len(vertices)} vertices, {len(faces)} faces")

    if return_normals:
        return vertices, faces, normals
    else:
        return vertices, faces, None


def _extract_mesh_data(shape) -> Tuple[List, List, List]:
    """Extract raw mesh data from shape faces"""
    vertices = []
    faces = []
    face_normals = []
    vertex_offset = 0

    # Explore all faces in the shape
    face_explorer = TopExp_Explorer(shape, TopAbs_FACE)  # type: ignore
    face_count = 0

    while face_explorer.More():
        face = face_explorer.Current()
        face_shape = topods.Face(face)
        location = BRep_Tool.Location(face_shape)  # type: ignore
        triangulation = BRep_Tool.Triangulation(face_shape, location)

        if triangulation:
            face_count += 1

            # Extract vertices for this face
            face_vertices = []
            for i in range(1, triangulation.NbNodes() + 1):
                pnt = triangulation.Node(i)
                face_vertices.append([pnt.X(), pnt.Y(), pnt.Z()])
                vertices.append([pnt.X(), pnt.Y(), pnt.Z()])

            # Extract triangles for this face
            for i in range(1, triangulation.NbTriangles() + 1):
                triangle = triangulation.Triangle(i)
                n1, n2, n3 = triangle.Get()

                # Convert to 0-based indexing and add vertex offset
                face_indices = [
                    n1 - 1 + vertex_offset,
                    n2 - 1 + vertex_offset,
                    n3 - 1 + vertex_offset
                ]
                faces.append(face_indices)

                # Compute face normal
                if len(face_vertices) >= 3:
                    v1 = np.array(face_vertices[n1 - 1])
                    v2 = np.array(face_vertices[n2 - 1])
                    v3 = np.array(face_vertices[n3 - 1])
                    normal = _compute_triangle_normal(v1, v2, v3)
                    face_normals.append(normal)
                else:
                    raise MeshExtractionError("Face has insufficient vertices for normal computation")

            vertex_offset += triangulation.NbNodes()

        face_explorer.Next()

    if face_count == 0:
        raise MeshExtractionError("No faces found in shape")

    logger.debug(f"Processed {face_count} faces, extracted {len(vertices)} vertices and {len(faces)} triangles")
    return vertices, faces, face_normals


def _compute_triangle_normal(v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> List[float]:
    """Compute normal vector for a triangle defined by three vertices"""
    # Compute edge vectors
    edge1 = v2 - v1
    edge2 = v3 - v1

    # Compute cross product
    normal = np.cross(edge1, edge2)

    # Normalize
    norm = np.linalg.norm(normal)
    if norm > 1e-12:
        normal = normal / norm
    else:
        raise MeshExtractionError("Degenerate triangle detected - cannot compute normal")

    return normal.tolist()


def _compute_face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute face normals for all triangles"""
    normals = []

    for face in faces:
        if len(face) >= 3:
            v1 = vertices[face[0]]
            v2 = vertices[face[1]]
            v3 = vertices[face[2]]
            normal = _compute_triangle_normal(v1, v2, v3)
            normals.append(normal)
        else:
            raise MeshExtractionError("Face has insufficient vertices for normal computation")

    return np.array(normals, dtype=np.float32)


def _merge_duplicate_vertices(vertices: np.ndarray, faces: np.ndarray,
                             tolerance: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Merge duplicate vertices and update face indices"""
    # Find unique vertices
    unique_vertices = []
    vertex_map = {}  # Old index -> new index

    for i, vertex in enumerate(vertices):
        # Check if this vertex already exists
        found_duplicate = False
        for j, unique_vertex in enumerate(unique_vertices):
            if np.allclose(vertex, unique_vertex, atol=tolerance):
                vertex_map[i] = j
                found_duplicate = True
                break

        if not found_duplicate:
            vertex_map[i] = len(unique_vertices)
            unique_vertices.append(vertex)

    # Update face indices
    new_faces = []
    for face in faces:
        new_face = [vertex_map[idx] for idx in face]
        new_faces.append(new_face)

    merged_vertices = np.array(unique_vertices, dtype=np.float32)
    merged_faces = np.array(new_faces, dtype=np.int32)

    logger.debug(f"Merged vertices: {len(vertices)} -> {len(merged_vertices)}")

    return merged_vertices, merged_faces


def extract_wireframe_from_shape(shape,
                                sample_points: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract wireframe (edges) from an OpenCASCADE shape.

    Args:
        shape: OpenCASCADE TopoDS_Shape
        sample_points: Number of points to sample along each edge

    Returns:
        Tuple of (points, lines):
        - points: (N, 3) array of point coordinates
        - lines: (M, 2) array of line segment indices
    """
    points = []
    lines = []
    point_index = 0

    # Explore all edges in the shape
    edge_explorer = TopExp_Explorer(shape, TopAbs_EDGE)  # type: ignore

    while edge_explorer.More():
        edge = edge_explorer.Current()

        # Sample points along the edge
        edge_points = _sample_edge_points(edge, sample_points)

        # Add points and create line segments
        start_index = point_index
        for point in edge_points:
            points.append(point)
            if point_index > start_index:
                lines.append([point_index - 1, point_index])
            point_index += 1

        edge_explorer.Next()

    if len(points) == 0:
        raise MeshExtractionError("No wireframe data found in shape")

    points = np.array(points, dtype=np.float32)
    lines = np.array(lines, dtype=np.int32)

    logger.info(f"Extracted wireframe: {len(points)} points, {len(lines)} lines")
    return points, lines


def _sample_edge_points(edge, num_points: int) -> List:
    """Sample points along an edge"""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.GCPnts import GCPnts_UniformAbscissa

    # Create curve adaptor
    curve_adaptor = BRepAdaptor_Curve(edge)

    # Sample points uniformly along the curve
    points = []
    first_param = curve_adaptor.FirstParameter()
    last_param = curve_adaptor.LastParameter()

    for i in range(num_points):
        if num_points == 1:
            param = (first_param + last_param) / 2
        else:
            param = first_param + (last_param - first_param) * i / (num_points - 1)

        point = curve_adaptor.Value(param)
        points.append([point.X(), point.Y(), point.Z()])

    return points


def get_shape_bounds(shape) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get bounding box of a shape.

    Args:
        shape: OpenCASCADE TopoDS_Shape

    Returns:
        Tuple of (min_point, max_point) as numpy arrays
    """
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib

    # Create bounding box
    bbox = Bnd_Box()
    brepbndlib.Add(shape, bbox)

    # Get bounds
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

    min_point = np.array([xmin, ymin, zmin], dtype=np.float32)
    max_point = np.array([xmax, ymax, zmax], dtype=np.float32)

    return min_point, max_point


def mesh_statistics(vertices: np.ndarray, faces: np.ndarray) -> Dict[str, Any]:
    """
    Compute statistics about a triangle mesh.

    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of triangle vertex indices

    Returns:
        Dictionary with mesh statistics
    """
    stats: Dict[str, Any] = {
        'num_vertices': len(vertices),
        'num_faces': len(faces),
        'num_edges': len(faces) * 3 // 2,  # Approximate for closed meshes
    }

    # Compute bounding box
    min_coords = np.min(vertices, axis=0)
    max_coords = np.max(vertices, axis=0)
    stats['bounding_box'] = {
        'min': min_coords.tolist(),
        'max': max_coords.tolist(),
        'size': (max_coords - min_coords).tolist()
    }

    # Compute center
    stats['center'] = np.mean(vertices, axis=0).tolist()

    # Compute approximate surface area
    total_area = 0.0
    for face in faces:
        if len(face) >= 3:
            v1 = vertices[face[0]]
            v2 = vertices[face[1]]
            v3 = vertices[face[2]]

            # Triangle area using cross product
            edge1 = v2 - v1
            edge2 = v3 - v1
            cross = np.cross(edge1, edge2)
            area = 0.5 * np.linalg.norm(cross)
            total_area += area

    stats['surface_area'] = total_area

    # Compute edge lengths
    edge_lengths = []
    for face in faces:
        for i in range(3):
            v1 = vertices[face[i]]
            v2 = vertices[face[(i + 1) % 3]]
            length = np.linalg.norm(v2 - v1)
            edge_lengths.append(length)

    if edge_lengths:
        stats['edge_lengths'] = {
            'min': float(np.min(edge_lengths)),
            'max': float(np.max(edge_lengths)),
            'mean': float(np.mean(edge_lengths)),
            'std': float(np.std(edge_lengths))
        }

    return stats


# Convenience functions for easy integration
def shape_to_mesh(shape, quality='medium', return_normals=False):
    """
    Convert OCC shape to mesh with predefined quality settings.

    Args:
        shape: OpenCASCADE TopoDS_Shape
        quality: 'low', 'medium', 'high', or 'ultra'
        return_normals: Whether to return face normals

    Returns:
        Mesh data as tuple
    """
    quality_settings = {
        'low': {'linear_deflection': 0.5, 'angular_deflection': 0.5},
        'medium': {'linear_deflection': 0.1, 'angular_deflection': 0.1},
        'high': {'linear_deflection': 0.05, 'angular_deflection': 0.05},
        'ultra': {'linear_deflection': 0.01, 'angular_deflection': 0.01}
    }

    if quality not in quality_settings:
        raise ValueError(f"Invalid quality setting: {quality}. Must be one of {list(quality_settings.keys())}")

    settings = quality_settings[quality]

    return extract_mesh_from_shape(
        shape,
        linear_deflection=settings['linear_deflection'],
        angular_deflection=settings['angular_deflection'],
        return_normals=return_normals
    )


def shape_to_wireframe(shape, quality='medium'):
    """
    Convert OCC shape to wireframe with predefined quality settings.

    Args:
        shape: OpenCASCADE TopoDS_Shape
        quality: 'low', 'medium', 'high', or 'ultra'

    Returns:
        Wireframe data as tuple
    """
    quality_settings = {
        'low': 20,
        'medium': 50,
        'high': 100,
        'ultra': 200
    }

    if quality not in quality_settings:
        raise ValueError(f"Invalid quality setting: {quality}. Must be one of {list(quality_settings.keys())}")

    sample_points = quality_settings[quality]

    return extract_wireframe_from_shape(shape, sample_points=sample_points)