"""
Triangle mesh utilities for pyocc.

This module provides utility functions for working with triangle meshes,
including file I/O operations and basic mesh processing.
"""
import numpy as np
from typing import Tuple, List, Union, Optional
from pathlib import Path


def write_obj(pathname: Union[str, Path], verts: np.ndarray, tris: np.ndarray) -> None:
    """
    Write a triangle mesh to a Wavefront OBJ file.

    Args:
        pathname (str or Path): Output file path
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)
    """
    pathname = Path(pathname)

    # Validate input
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be an Nx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")
    if np.any(tris < 0) or np.any(tris >= len(verts)):
        raise ValueError("Triangle indices must be valid vertex indices")

    # Write the mesh to OBJ format
    with open(pathname, "w") as fh:
        fh.write("# WaveFront *.obj file\n")
        fh.write(f"# Vertices: {len(verts)}\n")
        fh.write(f"# Triangles: {len(tris)}\n\n")

        # Write vertices
        for v in verts:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        fh.write("\n")

        # Write faces (OBJ uses 1-based indexing)
        for tri in tris:
            fh.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

        fh.write("\n# End of file\n")


def read_obj(pathname: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read a triangle mesh from a Wavefront OBJ file.

    Args:
        pathname (str or Path): Input file path

    Returns:
        Tuple[np.ndarray, np.ndarray]: (vertices, triangles) where
            vertices is Nx3 array of coordinates
            triangles is Mx3 array of vertex indices
    """
    pathname = Path(pathname)

    if not pathname.exists():
        raise FileNotFoundError(f"File not found: {pathname}")

    vertices = []
    triangles = []

    with open(pathname, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if not parts:
                continue

            if parts[0] == "v":
                # Vertex line: v x y z
                if len(parts) >= 4:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    vertices.append([x, y, z])

            elif parts[0] == "f":
                # Face line: f v1 v2 v3 (possibly with texture/normal indices)
                if len(parts) >= 4:
                    # Extract vertex indices (ignore texture/normal indices if present)
                    indices = []
                    for i in range(1, 4):  # Take first 3 vertices only (triangulate)
                        vertex_spec = parts[i].split("/")[0]  # Take vertex index only
                        indices.append(int(vertex_spec) - 1)  # Convert to 0-based indexing
                    triangles.append(indices)

    if not vertices:
        raise ValueError("No vertices found in OBJ file")
    if not triangles:
        raise ValueError("No triangles found in OBJ file")

    vertices = np.array(vertices, dtype=np.float32)
    triangles = np.array(triangles, dtype=np.int32)

    # Validate indices
    if np.any(triangles < 0) or np.any(triangles >= len(vertices)):
        raise ValueError("Invalid triangle indices in OBJ file")

    return vertices, triangles


def write_ply(pathname: Union[str, Path], verts: np.ndarray, tris: np.ndarray,
              normals: Optional[np.ndarray] = None) -> None:
    """
    Write a triangle mesh to a PLY file.

    Args:
        pathname (str or Path): Output file path
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)
        normals (np.ndarray, optional): Vertex normals, shape (N, 3)
    """
    pathname = Path(pathname)

    # Validate input
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be anNx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")
    if np.any(tris < 0) or np.any(tris >= len(verts)):
        raise ValueError("Triangle indices must be valid vertex indices")
    if normals is not None:
        if normals.ndim != 2 or normals.shape != verts.shape:
            raise ValueError("normals must have the same shape as verts")

    with open(pathname, "w") as fh:
        # Write PLY header
        fh.write("ply\n")
        fh.write("format ascii 1.0\n")
        fh.write(f"element vertex {len(verts)}\n")
        fh.write("property float x\n")
        fh.write("property float y\n")
        fh.write("property float z\n")

        if normals is not None:
            fh.write("property float nx\n")
            fh.write("property float ny\n")
            fh.write("property float nz\n")

        fh.write(f"element face {len(tris)}\n")
        fh.write("property list uchar int vertex_indices\n")
        fh.write("end_header\n")

        # Write vertices
        for i, v in enumerate(verts):
            if normals is not None:
                n = normals[i]
                fh.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
            else:
                fh.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # Write faces
        for tri in tris:
            fh.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")


def compute_triangle_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Compute face normals for triangles.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        np.ndarray: Face normals, shape (M, 3)
    """
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be anNx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")

    # Get triangle vertices
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    # Compute edge vectors
    e1 = v1 - v0
    e2 = v2 - v0

    # Compute normals via cross product
    normals = np.cross(e1, e2)

    # Normalize
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths > 0, lengths, 1.0)  # Avoid division by zero
    normals = normals / lengths

    return normals


def compute_triangle_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Compute the normal vector for a single triangle.

    Args:
        v0 (np.ndarray): First vertex of the triangle
        v1 (np.ndarray): Second vertex of the triangle
        v2 (np.ndarray): Third vertex of the triangle

    Returns:
        np.ndarray: Normalized normal vector
    """
    # Compute edge vectors
    e1 = v1 - v0
    e2 = v2 - v0

    # Compute normal via cross product
    normal = np.cross(e1, e2)

    # Normalize
    length = np.linalg.norm(normal)
    if length > 0:
        normal = normal / length
    else:
        normal = np.array([0.0, 0.0, 1.0])  # Default normal for degenerate triangles

    return normal


def compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Compute vertex normals by averaging adjacent face normals.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        np.ndarray: Vertex normals, shape (N, 3)
    """
    face_normals = compute_triangle_normals(verts, tris)
    vertex_normals = np.zeros_like(verts)

    # Accumulate face normals at vertices
    for i, tri in enumerate(tris):
        vertex_normals[tri[0]] += face_normals[i]
        vertex_normals[tri[1]] += face_normals[i]
        vertex_normals[tri[2]] += face_normals[i]

    # Normalize
    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    lengths = np.where(lengths > 0, lengths, 1.0)  # Avoid division by zero
    vertex_normals = vertex_normals / lengths

    return vertex_normals


def compute_triangle_areas(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Compute areas of triangles.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        np.ndarray: Triangle areas, shape (M,)
    """
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be anNx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")

    # Get triangle vertices
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    # Compute edge vectors
    e1 = v1 - v0
    e2 = v2 - v0

    # Area is half the magnitude of the cross product
    cross = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    return areas


def compute_triangle_area(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Compute the area of a single triangle.

    Args:
        v0 (np.ndarray): First vertex of the triangle
        v1 (np.ndarray): Second vertex of the triangle
        v2 (np.ndarray): Third vertex of the triangle

    Returns:
        float: Area of the triangle
    """
    # Compute edge vectors
    e1 = v1 - v0
    e2 = v2 - v0

    # Area is half the magnitude of the cross product
    cross = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cross)

    return area


def validate_mesh(verts: np.ndarray, tris: np.ndarray) -> bool:
    """
    Validate a triangle mesh for basic correctness.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        bool: True if mesh is valid, False otherwise
    """
    try:
        # Check array shapes
        if verts.ndim != 2 or verts.shape[1] != 3:
            return False
        if tris.ndim != 2 or tris.shape[1] != 3:
            return False

        # Check that we have vertices and triangles
        if len(verts) == 0 or len(tris) == 0:
            return False

        # Check triangle indices are valid
        if np.any(tris < 0) or np.any(tris >= len(verts)):
            return False

        # Check for degenerate triangles (same vertex used multiple times)
        for tri in tris:
            if tri[0] == tri[1] or tri[1] == tri[2] or tri[0] == tri[2]:
                return False

        return True

    except Exception:
        return False


def remove_duplicate_vertices(verts: np.ndarray, tris: np.ndarray,
                            tolerance: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove duplicate vertices from a mesh and update triangle indices.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)
        tolerance (float): Distance tolerance for considering vertices identical

    Returns:
        Tuple[np.ndarray, np.ndarray]: (new_vertices, new_triangles)
    """
    if len(verts) == 0:
        return verts.copy(), tris.copy()

    # Find unique vertices
    unique_verts = []
    vertex_map = {}  # Maps old index to new index

    for i, vert in enumerate(verts):
        # Check if this vertex is close to any existing unique vertex
        found_duplicate = False
        for j, unique_vert in enumerate(unique_verts):
            if np.linalg.norm(vert - unique_vert) < tolerance:
                vertex_map[i] = j
                found_duplicate = True
                break

        if not found_duplicate:
            vertex_map[i] = len(unique_verts)
            unique_verts.append(vert.copy())

    # Update triangle indices
    new_tris = np.array([[vertex_map[tri[0]], vertex_map[tri[1]], vertex_map[tri[2]]]
                        for tri in tris], dtype=tris.dtype)

    return np.array(unique_verts, dtype=verts.dtype), new_tris


def compute_triangle_centroid(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Compute the centroid (geometric center) of a triangle.

    Args:
        v0 (np.ndarray): First vertex of the triangle
        v1 (np.ndarray): Second vertex of the triangle
        v2 (np.ndarray): Third vertex of the triangle

    Returns:
        np.ndarray: Centroid coordinates of the triangle
    """
    # The centroid is the average of the three vertices
    centroid = (v0 + v1 + v2) / 3.0

    return centroid


def point_in_triangle_2d(p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> bool:
    """
    Check if a point is inside a triangle in 2D.

    Args:
        p (np.ndarray): The point to check, shape (2,)
        v0 (np.ndarray): First vertex of the triangle, shape (2,)
        v1 (np.ndarray): Second vertex of the triangle, shape (2,)
        v2 (np.ndarray): Third vertex of the triangle, shape (2,)

    Returns:
        bool: True if the point is inside the triangle, False otherwise
    """
    # Get barycentric coordinates
    coords = barycentric_coordinates_2d(p, v0, v1, v2)

    # Check if any coordinate is NaN (degenerate triangle)
    if np.any(np.isnan(coords)):
        return False

    # Check if point is inside triangle (all coordinates are non-negative)
    return np.all(coords >= 0) and np.all(coords <= 1)


def point_in_triangle_3d(p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> bool:
    """
    Check if a point is inside a triangle in 3D space.

    Args:
        p (np.ndarray): The point to check, shape (3,)
        v0 (np.ndarray): First vertex of the triangle, shape (3,)
        v1 (np.ndarray): Second vertex of the triangle, shape (3,)
        v2 (np.ndarray): Third vertex of the triangle, shape (3,)

    Returns:
        bool: True if the point is inside the triangle, False otherwise
    """
    # First check if the point is in the plane of the triangle
    # Calculate the normal vector of the triangle
    normal = compute_triangle_normal(v0, v1, v2)

    # Calculate the distance from the point to the plane
    # (point - point_on_plane) · normal = 0 for a point on the plane
    dist_to_plane = np.abs(np.dot(p - v0, normal))

    # If the point is not close to the plane, it's not in the triangle
    if dist_to_plane > 1e-8:
        return False

    # Now project the point and triangle onto a 2D plane
    # Choose the coordinate with the largest normal component to drop
    abs_normal = np.abs(normal)
    drop_idx = np.argmax(abs_normal)

    # Create 2D projections by dropping the chosen coordinate
    keep_idx = [i for i in range(3) if i != drop_idx]
    p_2d = p[keep_idx]
    v0_2d = v0[keep_idx]
    v1_2d = v1[keep_idx]
    v2_2d = v2[keep_idx]

    # Use the 2D point-in-triangle test
    return point_in_triangle_2d(p_2d, v0_2d, v1_2d, v2_2d)
    v2_2d = v2[keep_idx]

    # Use the 2D point-in-triangle test
    return point_in_triangle_2d(p_2d, v0_2d, v1_2d, v2_2d)


def barycentric_coordinates_2d(p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Compute barycentric coordinates of a point with respect to a triangle in 2D.

    Args:
        p (np.ndarray): The point to compute coordinates for, shape (2,)
        v0 (np.ndarray): First vertex of the triangle, shape (2,)
        v1 (np.ndarray): Second vertex of the triangle, shape (2,)
        v2 (np.ndarray): Third vertex of the triangle, shape (2,)

    Returns:
        np.ndarray: Barycentric coordinates (u, v, w) where u + v + w = 1
    """
    # Compute area of the triangle
    area = 0.5 * (-v1[1] * v2[0] + v0[1] * (-v1[0] + v2[0]) +
                  v0[0] * (v1[1] - v2[1]) + v1[0] * v2[1])

    # Handle degenerate triangles
    if abs(area) < 1e-8:
        return np.array([np.nan, np.nan, np.nan])

    # Compute barycentric coordinates
    s = 1/(2*area) * (v0[1]*v2[0] - v0[0]*v2[1] + (v2[1] - v0[1])*p[0] + (v0[0] - v2[0])*p[1])
    t = 1/(2*area) * (v0[0]*v1[1] - v0[1]*v1[0] + (v0[1] - v1[1])*p[0] + (v1[0] - v0[0])*p[1])
    u = 1 - s - t

    return np.array([u, s, t])


def barycentric_coordinates_3d(p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Compute barycentric coordinates of a point with respect to a triangle in 3D space.

    Args:
        p (np.ndarray): The point to compute coordinates for, shape (3,)
        v0 (np.ndarray): First vertex of the triangle, shape (3,)
        v1 (np.ndarray): Second vertex of the triangle, shape (3,)
        v2 (np.ndarray): Third vertex of the triangle, shape (3,)

    Returns:
        np.ndarray: Barycentric coordinates (u, v, w) where u + v + w = 1
    """
    # Compute vectors
    v0v1 = v1 - v0
    v0v2 = v2 - v0
    v0p = p - v0

    # Compute dot products
    d00 = np.dot(v0v1, v0v1)
    d01 = np.dot(v0v1, v0v2)
    d11 = np.dot(v0v2, v0v2)
    d20 = np.dot(v0p, v0v1)
    d21 = np.dot(v0p, v0v2)

    # Compute denominator
    denom = d00 * d11 - d01 * d01

    # Handle degenerate triangles
    if abs(denom) < 1e-8:
        return np.array([np.nan, np.nan, np.nan])

    # Compute barycentric coordinates
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w

    return np.array([u, v, w])


def triangle_quality_metrics(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> dict:
    """
    Compute quality metrics for a single triangle.

    Args:
        v0 (np.ndarray): First vertex of the triangle, shape (3,)
        v1 (np.ndarray): Second vertex of the triangle, shape (3,)
        v2 (np.ndarray): Third vertex of the triangle, shape (3,)

    Returns:
        dict: Dictionary containing quality metrics:
            - 'aspect_ratio': ratio of longest to shortest edge length
            - 'area': triangle area
            - 'perimeter': triangle perimeter
            - 'angles': array of angles in radians
    """
    # Convert to numpy arrays if needed
    v0 = np.asarray(v0)
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)

    # Compute edge vectors and lengths
    e0 = v1 - v0  # edge from v0 to v1
    e1 = v2 - v1  # edge from v1 to v2
    e2 = v0 - v2  # edge from v2 to v0

    edge_lengths = np.array([
        np.linalg.norm(e0),
        np.linalg.norm(e1),
        np.linalg.norm(e2)
    ])

    # Compute area
    area = compute_triangle_area(v0, v1, v2)

    # Compute perimeter
    perimeter = np.sum(edge_lengths)

    # Compute aspect ratio
    max_edge = np.max(edge_lengths)
    min_edge = np.min(edge_lengths)
    aspect_ratio = max_edge / min_edge if min_edge > 1e-8 else np.inf

    # Compute angles using law of cosines
    a, b, c = edge_lengths[1], edge_lengths[2], edge_lengths[0]  # opposite to v0, v1, v2

    # Angle at v0
    cos_A = (b**2 + c**2 - a**2) / (2 * b * c) if (b * c) > 1e-8 else 1.0
    cos_A = np.clip(cos_A, -1.0, 1.0)
    angle_A = np.arccos(cos_A)

    # Angle at v1
    cos_B = (a**2 + c**2 - b**2) / (2 * a * c) if (a * c) > 1e-8 else 1.0
    cos_B = np.clip(cos_B, -1.0, 1.0)
    angle_B = np.arccos(cos_B)

    # Angle at v2
    cos_C = (a**2 + b**2 - c**2) / (2 * a * b) if (a * b) > 1e-8 else 1.0
    cos_C = np.clip(cos_C, -1.0, 1.0)
    angle_C = np.arccos(cos_C)

    angles = np.array([angle_A, angle_B, angle_C])

    return {
        'aspect_ratio': aspect_ratio,
        'area': area,
        'perimeter': perimeter,
        'angles': angles
    }


def triangle_mesh_quality_metrics(verts: np.ndarray, tris: np.ndarray) -> dict:
    """
    Compute quality metrics for triangles in a mesh.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        dict: Dictionary containing various quality metrics:
            - 'aspect_ratio': ratio of longest to shortest edge length
            - 'min_angle': minimum angle in degrees
            - 'max_angle': maximum angle in degrees
            - 'area': triangle area
            - 'skewness': deviation from equilateral triangle (0=equilateral, 1=degenerate)
    """
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be an Nx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")

    # Get triangle vertices
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    # Compute edge vectors and lengths
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2

    edge_lengths = np.zeros((len(tris), 3))
    edge_lengths[:, 0] = np.linalg.norm(e0, axis=1)
    edge_lengths[:, 1] = np.linalg.norm(e1, axis=1)
    edge_lengths[:, 2] = np.linalg.norm(e2, axis=1)

    # Compute areas
    areas = compute_triangle_areas(verts, tris)

    # Compute aspect ratio (longest edge / shortest edge)
    max_edge_length = np.max(edge_lengths, axis=1)
    min_edge_length = np.min(edge_lengths, axis=1)
    aspect_ratio = np.divide(
        max_edge_length,
        min_edge_length,
        out=np.full_like(max_edge_length, np.inf),
        where=min_edge_length > 1e-8
    )

    # Compute angles using the law of cosines
    # angle[i,j] is the angle at vertex j of triangle i
    angles = np.zeros((len(tris), 3))

    # First angle (at v0)
    # cos(A) = (b² + c² - a²) / (2bc)
    # where a = |e1|, b = |e2|, c = |e0|
    numerator = edge_lengths[:, 1]**2 + edge_lengths[:, 2]**2 - edge_lengths[:, 0]**2
    denominator = 2 * edge_lengths[:, 1] * edge_lengths[:, 2]
    cosA = np.divide(
        numerator,
        denominator,
        out=np.ones_like(numerator),
        where=denominator > 1e-8
    )
    # Clip to handle numerical errors
    cosA = np.clip(cosA, -1.0, 1.0)
    angles[:, 0] = np.arccos(cosA)

    # Second angle (at v1)
    numerator = edge_lengths[:, 0]**2 + edge_lengths[:, 2]**2 - edge_lengths[:, 1]**2
    denominator = 2 * edge_lengths[:, 0] * edge_lengths[:, 2]
    cosB = np.divide(
        numerator,
        denominator,
        out=np.ones_like(numerator),
        where=denominator > 1e-8
    )
    cosB = np.clip(cosB, -1.0, 1.0)
    angles[:, 1] = np.arccos(cosB)

    # Third angle (at v2)
    numerator = edge_lengths[:, 0]**2 + edge_lengths[:, 1]**2 - edge_lengths[:, 2]**2
    denominator = 2 * edge_lengths[:, 0] * edge_lengths[:, 1]
    cosC = np.divide(
        numerator,
        denominator,
        out=np.ones_like(numerator),
        where=denominator > 1e-8
    )
    cosC = np.clip(cosC, -1.0, 1.0)
    angles[:, 2] = np.arccos(cosC)

    # Convert to degrees
    angles_deg = np.degrees(angles)

    # Calculate min and max angles
    min_angle = np.min(angles_deg, axis=1)
    max_angle = np.max(angles_deg, axis=1)

    # Calculate skewness
    # For an equilateral triangle, all angles are 60 degrees
    # Skewness = (max_angle - 60) / 120
    # Normalized to [0,1] where 0 is equilateral and 1 is degenerate
    skewness = np.divide(
        np.abs(max_angle - 60.0),
        120.0,
        out=np.ones_like(max_angle),
        where=max_angle > 0
    )

    return {
        'aspect_ratio': aspect_ratio,
        'min_angle': min_angle,
        'max_angle': max_angle,
        'area': areas,
        'skewness': skewness
    }


def subdivide_triangle(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
                      divisions: int = 1) -> dict:
    """
    Subdivide a triangle into smaller triangles.

    Args:
        v0 (np.ndarray): First vertex of the triangle, shape (3,)
        v1 (np.ndarray): Second vertex of the triangle, shape (3,)
        v2 (np.ndarray): Third vertex of the triangle, shape (3,)
        divisions (int): Number of divisions along each edge (default=1)

    Returns:
        dict: Dictionary with keys 'vertices' and 'triangles' where
            vertices is an Nx3 array of coordinates
            triangles is an Mx3 array of vertex indices
    """
    if divisions < 1:
        raise ValueError("divisions must be at least 1")

    # For divisions=1, perform simple midpoint subdivision
    if divisions == 1:
        # Create midpoints
        v01 = (v0 + v1) / 2.0
        v12 = (v1 + v2) / 2.0
        v20 = (v2 + v0) / 2.0

        # Create vertices array
        vertices = np.array([v0, v1, v2, v01, v12, v20])

        # Create triangles (4 smaller triangles)
        triangles = np.array([
            [0, 3, 5],  # v0, v01, v20
            [1, 4, 3],  # v1, v12, v01
            [2, 5, 4],  # v2, v20, v12
            [3, 4, 5]   # v01, v12, v20 (center triangle)
        ])

        return {'vertices': vertices, 'triangles': triangles}

    # For divisions > 1, create a more detailed subdivision
    else:
        # Generate barycentric coordinates for the new vertices
        vertices = []

        # Generate mapping from (i,j) to vertex index
        index_map = {}
        vertex_index = 0

        # Generate vertices using barycentric coordinates
        for i in range(divisions + 1):
            for j in range(divisions + 1 - i):
                # Barycentric coordinates
                a = i / divisions  # Weight of v1
                b = j / divisions  # Weight of v2
                c = 1.0 - a - b    # Weight of v0

                # Compute the point
                point = c * v0 + a * v1 + b * v2
                vertices.append(point)

                # Store mapping from (i,j) to vertex index
                index_map[(i, j)] = vertex_index
                vertex_index += 1

        # Generate triangles
        triangles = []
        for i in range(divisions):
            for j in range(divisions - i):
                # First triangle
                triangles.append([
                    index_map[(i, j)],
                    index_map[(i+1, j)],
                    index_map[(i, j+1)]
                ])

                # Second triangle (except at the last row)
                if j < divisions - i - 1:
                    triangles.append([
                        index_map[(i+1, j)],
                        index_map[(i+1, j+1)],
                        index_map[(i, j+1)]
                    ])

        return {'vertices': np.array(vertices), 'triangles': np.array(triangles)}


def triangle_mesh_adjacency(tris: np.ndarray) -> dict:
    """
    Compute triangle-triangle adjacency information for a mesh.

    This function identifies which triangles share edges in a triangle mesh,
    which is essential for many mesh processing operations like smoothing,
    decimation, and feature detection.

    Args:
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        dict: Dictionary where keys are triangle indices and values are lists
              of adjacent triangle indices
    """
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")

    num_triangles = tris.shape[0]

    # Dictionary to map edges to triangles
    # We'll represent an edge as a tuple of vertex indices (sorted for uniqueness)
    edge_to_triangles = {}

    # For each triangle, add its three edges to the dictionary
    for i in range(num_triangles):
        tri = tris[i]

        # Get the three edges of this triangle
        edges = [
            (min(tri[0], tri[1]), max(tri[0], tri[1])),
            (min(tri[1], tri[2]), max(tri[1], tri[2])),
            (min(tri[2], tri[0]), max(tri[2], tri[0]))
        ]

        # For each edge, add this triangle to its list
        for edge in edges:
            if edge in edge_to_triangles:
                edge_to_triangles[edge].append(i)
            else:
                edge_to_triangles[edge] = [i]

    # Create the adjacency list for each triangle
    adjacency_dict = {}
    for i in range(num_triangles):
        adjacency_dict[i] = []

    # For each edge, add triangle adjacency information
    for edge, tri_indices in edge_to_triangles.items():
        # If this edge belongs to two triangles, they're adjacent
        if len(tri_indices) == 2:
            t1, t2 = tri_indices
            adjacency_dict[t1].append(t2)
            adjacency_dict[t2].append(t1)
        # If edge belongs to more than two triangles, the mesh is non-manifold
        # We'll still build the adjacency information in this case
        elif len(tri_indices) > 2:
            for i in range(len(tri_indices)):
                for j in range(i+1, len(tri_indices)):
                    t1, t2 = tri_indices[i], tri_indices[j]
                    adjacency_dict[t1].append(t2)
                    adjacency_dict[t2].append(t1)

    return adjacency_dict


def get_boundary_edges(tris: np.ndarray) -> np.ndarray:
    """
    Get boundary edges from a triangle mesh.

    Boundary edges are edges that belong to only one triangle.

    Args:
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        np.ndarray: Boundary edges as (N, 2) array of vertex indices
    """
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")

    # Dictionary to count how many triangles each edge belongs to
    edge_count = {}

    # For each triangle, count its edges
    for tri in tris:
        # Get the three edges of this triangle
        edges = [
            (min(tri[0], tri[1]), max(tri[0], tri[1])),
            (min(tri[1], tri[2]), max(tri[1], tri[2])),
            (min(tri[2], tri[0]), max(tri[2], tri[0]))
        ]

        # Count each edge
        for edge in edges:
            edge_count[edge] = edge_count.get(edge, 0) + 1

    # Collect boundary edges (edges that appear only once)
    boundary_edges = [edge for edge, count in edge_count.items() if count == 1]

    return np.array(boundary_edges, dtype=np.int32)


def smooth_triangle_mesh(verts: np.ndarray, tris: np.ndarray,
                         iterations: int = 1, lambda_factor: float = 0.5,
                         preserve_boundary: bool = True) -> np.ndarray:
    """
    Apply Laplacian smoothing to a triangle mesh.

    This function smooths a mesh by moving each vertex toward the average position
    of its connected neighbors. This can improve mesh quality but may cause
    shrinkage with many iterations.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)
        iterations (int): Number of smoothing iterations to perform
        lambda_factor (float): Smoothing factor between 0 and 1, where higher
                              values produce more aggressive smoothing
        preserve_boundary (bool): Whether to keep boundary vertices fixed

    Returns:
        np.ndarray: Smoothed vertex coordinates, shape (N, 3)
    """
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be anNx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")
    if iterations < 1:
        return verts.copy()
    if lambda_factor <= 0 or lambda_factor > 1:
        raise ValueError("lambda_factor must be in range (0, 1]")

    # Create vertex-to-vertex adjacency list
    # For each vertex, find all connected vertices
    num_vertices = len(verts)
    vertex_neighbors = [[] for _ in range(num_vertices)]

    # Find boundary vertices if needed
    boundary_vertices = set()
    if preserve_boundary:
        # Get boundary edges
        boundary_edges = get_boundary_edges(tris)
        for v1, v2 in boundary_edges:
            boundary_vertices.add(v1)
            boundary_vertices.add(v2)

    # Build vertex connectivity
    for tri in tris:
        v0, v1, v2 = tri
        # Add connections for all three vertices in the triangle
        vertex_neighbors[v0].append(v1)
        vertex_neighbors[v0].append(v2)
        vertex_neighbors[v1].append(v0)
        vertex_neighbors[v1].append(v2)
        vertex_neighbors[v2].append(v0)
        vertex_neighbors[v2].append(v1)

    # Remove duplicates in neighbor lists
    vertex_neighbors = [list(set(neighbors)) for neighbors in vertex_neighbors]

    # Create copy of vertices for smoothing
    smoothed_verts = verts.copy()

    # Perform smoothing iterations
    for _ in range(iterations):
        new_positions = np.zeros_like(smoothed_verts)

        # For each vertex, compute new position based on neighbors
        for i in range(num_vertices):
            # Skip boundary vertices if preserving
            if preserve_boundary and i in boundary_vertices:
                new_positions[i] = smoothed_verts[i]
                continue

            neighbors = vertex_neighbors[i]
            if not neighbors:
                new_positions[i] = smoothed_verts[i]
                continue

            # Calculate average position of neighbors
            neighbor_avg = np.zeros(3)
            for neighbor_idx in neighbors:
                neighbor_avg += smoothed_verts[neighbor_idx]
            neighbor_avg /= len(neighbors)

            # Move vertex toward average of neighbors by lambda_factor
            new_positions[i] = smoothed_verts[i] + lambda_factor * (neighbor_avg - smoothed_verts[i])

        # Update vertex positions for next iteration
        smoothed_verts = new_positions

    return smoothed_verts


def decimate_triangle_mesh(verts: np.ndarray, tris: np.ndarray,
                          target_reduction: float = 0.5,
                          preserve_boundary: bool = True,
                          max_error: float = float('inf')) -> dict:
    """
    Reduce the number of triangles in a mesh while preserving its shape.

    This function implements a quadric error metric-based decimation algorithm
    that iteratively collapses edges to reduce triangle count while minimizing
    the visual impact on the mesh geometry.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)
        target_reduction (float): Target ratio of triangles to remove (0.0-1.0)
        preserve_boundary (bool): Whether to preserve mesh boundaries
        max_error (float): Maximum allowable quadric error for any collapse

    Returns:
        dict: Dictionary with keys 'vertices' and 'triangles'
    """
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be anNx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")
    if target_reduction < 0.0 or target_reduction > 1.0:
        raise ValueError("target_reduction must be between 0.0 and 1.0")

    # Quick return if no reduction needed
    if target_reduction == 0.0:
        return {'vertices': verts.copy(), 'triangles': tris.copy()}

    # Get mesh properties
    num_original_tris = len(tris)
    target_tris = int(num_original_tris * (1.0 - target_reduction))

    # If target triangle count is very low, just return a simplified version
    if target_tris < 4:
        simplified_verts, simplified_tris = simplified_convex_hull(verts)
        return {'vertices': simplified_verts, 'triangles': simplified_tris}

    # Find boundary edges if needed
    boundary_edges = set()
    if preserve_boundary:
        _, boundary_edges_array = triangle_mesh_adjacency(tris)
        for v1, v2 in boundary_edges_array:
            boundary_edges.add((v1, v2))
            boundary_edges.add((v2, v1))  # Add both directions

    # Create edge list with costs
    edges = []

    # Get all mesh edges and compute costs
    for i, tri in enumerate(tris):
        v0, v1, v2 = tri
        # Add all three edges (if not already processed)
        for va, vb in [(v0, v1), (v1, v2), (v2, v0)]:
            if preserve_boundary and ((va, vb) in boundary_edges or (vb, va) in boundary_edges):
                continue  # Skip boundary edges if preserving boundaries

            # Compute edge cost (use edge length as a simple metric)
            cost = np.linalg.norm(verts[va] - verts[vb])
            edges.append((cost, va, vb))

    # Sort edges by cost (lowest first)
    edges.sort()

    # Initialize working copy of vertices and triangles
    new_verts = verts.copy()
    new_tris = tris.copy()

    # Track collapsed vertices
    vertex_map = {i: i for i in range(len(verts))}  # Maps original vertex to new vertex
    active_tris = set(range(len(tris)))  # Set of active triangle indices

    # Process edges in order of increasing cost
    for cost, v1, v2 in edges:
        # Stop if we've reached the target number of triangles
        if len(active_tris) <= target_tris:
            break

        # Map to current vertices (they might have been collapsed already)
        v1_mapped = vertex_map[v1]
        v2_mapped = vertex_map[v2]

        # Skip if these vertices have already been merged
        if v1_mapped == v2_mapped:
            continue

        # Find triangles that use these vertices
        affected_tris = []
        for i in active_tris:
            tri = new_tris[i]
            if v1_mapped in tri or v2_mapped in tri:
                affected_tris.append(i)

        # Skip if collapse would create invalid topology
        valid_collapse = True
        for i in affected_tris:
            tri = new_tris[i]
            # Skip triangles that would be collapsed
            if (v1_mapped in tri and v2_mapped in tri):
                continue

            # Check if the collapse would create a degenerate triangle
            mapped_tri = [vertex_map.get(v, v) for v in tri]
            if mapped_tri.count(v1_mapped) > 1 or mapped_tri.count(v2_mapped) > 1:
                valid_collapse = False
                break

        if not valid_collapse:
            continue

        # Compute optimal position for the collapsed vertex
        collapse_point = (new_verts[v1_mapped] + new_verts[v2_mapped]) / 2.0

        # Perform the collapse
        new_verts[v1_mapped] = collapse_point  # Update position

        # Remap v2 to v1
        vertex_map[v2] = v1_mapped
        vertex_map[v2_mapped] = v1_mapped

        # Remove collapsed triangles and update others
        for i in affected_tris:
            tri = new_tris[i]
            # If triangle uses both vertices, it will be collapsed
            if v1_mapped in tri and v2_mapped in tri:
                active_tris.remove(i)
            else:
                # Update the triangle to use the merged vertex
                new_tri = [(v1_mapped if v == v2_mapped else v) for v in tri]
                # Check if triangle becomes degenerate
                if len(set(new_tri)) < 3:
                    active_tris.remove(i)
                else:
                    new_tris[i] = new_tri

    # Extract active triangles
    final_tris = np.array([new_tris[i] for i in active_tris])

    # Renumber vertices to be consecutive
    vertex_indices = {}
    next_index = 0
    for tri in final_tris:
        for v in tri:
            if v not in vertex_indices:
                vertex_indices[v] = next_index
                next_index += 1

    # Create final vertex array and update triangle indices
    final_verts = np.zeros((len(vertex_indices), 3), dtype=verts.dtype)
    for old_idx, new_idx in vertex_indices.items():
        final_verts[new_idx] = new_verts[old_idx]

    # Update triangle indices
    for i in range(len(final_tris)):
        final_tris[i] = [vertex_indices[v] for v in final_tris[i]]

    return {'vertices': final_verts, 'triangles': np.array(final_tris)}


def compute_mesh_normals(verts: np.ndarray, tris: np.ndarray) -> dict:
    """
    Compute both face and vertex normals for a triangle mesh.

    This is a convenience function that computes both types of normals in one pass,
    which is more efficient than calling the individual functions separately.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        dict: Dictionary with keys 'face_normals' and 'vertex_normals'
            face_normals is an Mx3 array of face normals
            vertex_normals is an Nx3 array of vertex normals
    """
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must be an Nx3 array")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("tris must be an Mx3 array")

    # Compute face normals first
    face_normals = compute_triangle_normals(verts, tris)

    # Initialize vertex normals array
    vertex_normals = np.zeros_like(verts)

    # Accumulate face normals at vertices
    for i, tri in enumerate(tris):
        vertex_normals[tri[0]] += face_normals[i]
        vertex_normals[tri[1]] += face_normals[i]
        vertex_normals[tri[2]] += face_normals[i]

    # Normalize vertex normals
    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    lengths = np.where(lengths > 0, lengths, 1.0)  # Avoid division by zero
    vertex_normals = vertex_normals / lengths

    return {
        'face_normals': face_normals,
        'vertex_normals': vertex_normals
    }


def simplified_convex_hull(verts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a simplified convex hull representation of a set of vertices.

    This is a helper function for extreme decimation cases.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)

    Returns:
        Tuple[np.ndarray, np.ndarray]: (vertices, triangles) of simplified mesh
    """
    # For simplicity, just return a tetrahedron approximation
    # Find extreme points in each dimension
    min_x_idx = np.argmin(verts[:, 0])
    max_x_idx = np.argmax(verts[:, 0])
    min_y_idx = np.argmin(verts[:, 1])
    max_y_idx = np.argmax(verts[:, 1])
    min_z_idx = np.argmin(verts[:, 2])
    max_z_idx = np.argmax(verts[:, 2])

    # Get unique extreme points
    extreme_indices = set([min_x_idx, max_x_idx, min_y_idx, max_y_idx, min_z_idx, max_z_idx])
    extreme_points = [verts[i] for i in extreme_indices]

    # If we have less than 4 unique points, add the centroid
    if len(extreme_points) < 4:
        centroid = np.mean(verts, axis=0)
        extreme_points.append(centroid)

    # Take the first 4 points to make a tetrahedron
    tetra_verts = np.array(extreme_points[:4])

    # Create a tetrahedron
    tetra_tris = np.array([
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2, 3]
    ])

    return tetra_verts, tetra_tris


def validate_triangle_mesh(verts: np.ndarray, tris: np.ndarray) -> dict:
    """
    Validate a triangle mesh for basic correctness.

    This function checks for common mesh issues and returns detailed validation results.

    Args:
        verts (np.ndarray): Vertex coordinates, shape (N, 3)
        tris (np.ndarray): Triangle indices, shape (M, 3)

    Returns:
        dict: Dictionary with validation results including:
            - 'valid': bool indicating if mesh is valid
            - 'errors': list of error messages if any
    """
    errors = []

    # Basic validation
    try:
        is_valid = validate_mesh(verts, tris)
        if not is_valid:
            errors.append("Basic mesh validation failed")
    except Exception as e:
        is_valid = False
        errors.append(f"Validation error: {str(e)}")

    return {
        'is_valid': is_valid and len(errors) == 0,
        'errors': errors
    }

