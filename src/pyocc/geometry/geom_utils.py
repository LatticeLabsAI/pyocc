"""
Geometry utility functions for pyocc.

This module provides utility functions for converting between different
geometric representations, especially between NumPy arrays and OpenCASCADE
geometric types.
"""
import numpy as np
from typing import Union, Tuple, Any

from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec, gp_Dir, gp_Ax1, gp_Trsf
from OCC.Core.Bnd import Bnd_Box

from .box import Box


def tuple_to_numpy(tup: tuple) -> np.ndarray:
    """
    Convert a tuple to a NumPy array.

    Args:
        tup (tuple): Input tuple

    Returns:
        np.ndarray: NumPy array representation
    """
    return np.array(list(tup))


def gp_to_numpy(gp: Any) -> np.ndarray:
    """
    Convert OpenCASCADE geometry types to NumPy arrays.

    Args:
        gp: OpenCASCADE geometric object (gp_Pnt, gp_Pnt2d, gp_Dir, gp_Vec)

    Returns:
        np.ndarray: NumPy array representation

    Raises:
        NotImplementedError: For unsupported types
    """
    if isinstance(gp, gp_Pnt2d):
        return np.array([gp.X(), gp.Y()])
    elif isinstance(gp, (gp_Pnt, gp_Dir, gp_Vec)):
        return np.array([gp.X(), gp.Y(), gp.Z()])

    raise NotImplementedError(f"Conversion not implemented for type: {type(gp)}")


def box_to_geometry(bnd_box: Bnd_Box) -> Box:
    """
    Convert an OpenCASCADE bounding box to a pyocc Box.

    Args:
        bnd_box (Bnd_Box): OpenCASCADE bounding box

    Returns:
        Box: pyocc Box object
    """
    max_corner = bnd_box.CornerMax()
    min_corner = bnd_box.CornerMin()
    bb = Box(gp_to_numpy(min_corner))
    bb.encompass_point(gp_to_numpy(max_corner))
    return bb


def numpy_to_gp(np_point: np.ndarray) -> gp_Pnt:
    """
    Convert a 3D NumPy array to an OpenCASCADE point.

    Args:
        np_point (np.ndarray): 3D point as NumPy array

    Returns:
        gp_Pnt: OpenCASCADE point
    """
    if np_point.size != 3:
        raise ValueError("Point must have exactly 3 coordinates")
    return gp_Pnt(float(np_point[0]), float(np_point[1]), float(np_point[2]))


def numpy_to_gp_vec(np_vec: np.ndarray) -> gp_Vec:
    """
    Convert a 3D NumPy array to an OpenCASCADE vector.

    Args:
        np_vec (np.ndarray): 3D vector as NumPy array

    Returns:
        gp_Vec: OpenCASCADE vector
    """
    if np_vec.size != 3:
        raise ValueError("Vector must have exactly 3 components")
    return gp_Vec(float(np_vec[0]), float(np_vec[1]), float(np_vec[2]))


def numpy_to_gp_dir(np_vec: np.ndarray) -> gp_Dir:
    """
    Convert a 3D NumPy array to an OpenCASCADE direction.

    Args:
        np_vec (np.ndarray): 3D direction vector as NumPy array

    Returns:
        gp_Dir: OpenCASCADE direction (automatically normalized)
    """
    if np_vec.size != 3:
        raise ValueError("Direction must have exactly 3 components")
    return gp_Dir(float(np_vec[0]), float(np_vec[1]), float(np_vec[2]))


def to_numpy(any_2d_or_3d_type: Any, dtype=np.float32) -> np.ndarray:
    """
    Convert various geometric types to NumPy arrays.

    Args:
        any_2d_or_3d_type: Input geometric object
        dtype: NumPy data type for the output array

    Returns:
        np.ndarray: NumPy array representation

    Raises:
        ValueError: For unsupported types
    """
    if isinstance(any_2d_or_3d_type, gp_Pnt2d):
        return np.array([any_2d_or_3d_type.X(), any_2d_or_3d_type.Y()], dtype=dtype)
    elif isinstance(any_2d_or_3d_type, (gp_Pnt, gp_Dir, gp_Vec)):
        return np.array(
            [any_2d_or_3d_type.X(), any_2d_or_3d_type.Y(), any_2d_or_3d_type.Z()],
            dtype=dtype,
        )
    elif isinstance(any_2d_or_3d_type, (tuple, list)):
        if len(any_2d_or_3d_type) == 3:
            return np.array(
                [any_2d_or_3d_type[0], any_2d_or_3d_type[1], any_2d_or_3d_type[2]],
                dtype=dtype,
            )
        elif len(any_2d_or_3d_type) == 2:
            return np.array([any_2d_or_3d_type[0], any_2d_or_3d_type[1]], dtype=dtype)
    elif isinstance(any_2d_or_3d_type, gp_Trsf):
        # Convert the transform into a 4x4 homogeneous transform matrix
        mat = np.eye(4, dtype=dtype)
        for i in range(3):
            for j in range(4):
                mat[i, j] = any_2d_or_3d_type.Value(i+1, j+1)
        return mat
    elif isinstance(any_2d_or_3d_type, np.ndarray):
        return any_2d_or_3d_type.astype(dtype)

    raise ValueError(f"Unexpected type: {type(any_2d_or_3d_type)}")


def to_gp_pnt(any_2d_or_3d_type: Union[tuple, list, np.ndarray]) -> Union[gp_Pnt, gp_Pnt2d]:
    """
    Convert various types to OpenCASCADE points.

    Args:
        any_2d_or_3d_type: Input coordinates (2D or 3D)

    Returns:
        Union[gp_Pnt, gp_Pnt2d]: OpenCASCADE point object

    Raises:
        ValueError: For invalid coordinate dimensions
    """
    if len(any_2d_or_3d_type) == 3:
        return gp_Pnt(
            float(any_2d_or_3d_type[0]),
            float(any_2d_or_3d_type[1]),
            float(any_2d_or_3d_type[2]),
        )
    elif len(any_2d_or_3d_type) == 2:
        return gp_Pnt2d(float(any_2d_or_3d_type[0]), float(any_2d_or_3d_type[1]))

    raise ValueError(
        f"Unexpected length: {len(any_2d_or_3d_type)}. Need 2D or 3D subscriptable objects."
    )


def to_gp_dir(any_3d_type: Union[tuple, list, np.ndarray]) -> gp_Dir:
    """
    Convert 3D coordinates to OpenCASCADE direction.

    Args:
        any_3d_type: 3D direction coordinates

    Returns:
        gp_Dir: OpenCASCADE direction object

    Raises:
        AssertionError: If not exactly 3 coordinates
    """
    if len(any_3d_type) != 3:
        raise ValueError("Direction must have exactly 3 coordinates")

    return gp_Dir(
        float(any_3d_type[0]),
        float(any_3d_type[1]),
        float(any_3d_type[2])
    )


def to_gp_vec(any_3d_type: Union[tuple, list, np.ndarray]) -> gp_Vec:
    """
    Convert 3D coordinates to OpenCASCADE vector.

    Args:
        any_3d_type: 3D vector coordinates

    Returns:
        gp_Vec: OpenCASCADE vector object

    Raises:
        ValueError: If not exactly 3 coordinates
    """
    if len(any_3d_type) != 3:
        raise ValueError("Vector must have exactly 3 coordinates")

    return gp_Vec(
        float(any_3d_type[0]),
        float(any_3d_type[1]),
        float(any_3d_type[2])
    )


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """
    Normalize a vector to unit length.

    Args:
        vec (np.ndarray): Input vector

    Returns:
        np.ndarray: Normalized vector
    """
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec.copy()
    return vec / norm


def distance_point_to_point(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Calculate Euclidean distance between two points.

    Args:
        p1 (np.ndarray): First point
        p2 (np.ndarray): Second point

    Returns:
        float: Distance between points
    """
    return np.linalg.norm(p2 - p1)


def point_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Calculate Euclidean distance between two points.

    Args:
        p1 (np.ndarray): First point
        p2 (np.ndarray): Second point

    Returns:
        float: Distance between points
    """
    return np.linalg.norm(p2 - p1)


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate angle between two vectors in radians.

    Args:
        v1 (np.ndarray): First vector
        v2 (np.ndarray): Second vector

    Returns:
        float: Angle in radians [0, π]
    """
    v1_norm = normalize_vector(v1)
    v2_norm = normalize_vector(v2)

    # Clamp dot product to handle numerical errors
    dot_product = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
    return np.arccos(dot_product)


def vector_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate angle between two vectors in radians.
    
    This function computes the smallest angle between two vectors.
    
    Args:
        v1 (np.ndarray): First vector
        v2 (np.ndarray): Second vector
        
    Returns:
        float: Angle in radians [0, π]
    """
    v1_norm = normalize_vector(v1)
    v2_norm = normalize_vector(v2)
    
    # Clamp dot product to handle numerical errors
    dot = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
    return np.arccos(dot)


def project_point_to_line(point: np.ndarray, line_start: np.ndarray,
                         line_end: np.ndarray) -> np.ndarray:
    """
    Project a point onto a line.

    Args:
        point (np.ndarray): Point to project
        line_start (np.ndarray): Start of line segment
        line_end (np.ndarray): End of line segment

    Returns:
        np.ndarray: Projected point on the line
    """
    # Normalize the line direction vector
    line_dir_normalized = normalize_vector(line_end - line_start)
    
    # Vector from line_point to point
    vec_to_point = point - line_start
    
    # Project vec_to_point onto the line direction
    projection = np.dot(vec_to_point, line_dir_normalized)
    
    # Calculate the closest point on the line
    projected_point = line_start + projection * line_dir_normalized
    
    return projected_point


def point_line_distance(point: np.ndarray, line_point: np.ndarray, 
                       line_direction: np.ndarray) -> float:
    """
    Calculate the shortest distance from a point to a line.

    Args:
        point (np.ndarray): Point to calculate distance from
        line_point (np.ndarray): Point on the line
        line_direction (np.ndarray): Direction vector of the line

    Returns:
        float: Shortest distance from point to line
    """
    # Normalize the line direction vector
    line_dir_normalized = normalize_vector(line_direction)
    
    # Vector from line_point to point
    vec_to_point = point - line_point
    
    # Project vec_to_point onto the line direction
    projection = np.dot(vec_to_point, line_dir_normalized)
    
    # Calculate the closest point on the line
    closest_point = line_point + projection * line_dir_normalized
    
    # Return the distance between the original point and the closest point on the line
    return np.linalg.norm(point - closest_point)


def point_plane_distance(point: np.ndarray, plane_point: np.ndarray, 
                        plane_normal: np.ndarray) -> float:
    """
    Calculate the shortest distance from a point to a plane.

    Args:
        point (np.ndarray): Point to calculate distance from
        plane_point (np.ndarray): Point on the plane
        plane_normal (np.ndarray): Normal vector of the plane

    Returns:
        float: Shortest distance from point to plane
    """
    # Normalize the plane normal vector
    normal = normalize_vector(plane_normal)
    
    # Vector from plane_point to point
    vec_to_point = point - plane_point
    
    # The distance is the absolute value of the dot product
    # between the normalized normal and the vector to the point
    return abs(np.dot(normal, vec_to_point))


def project_point_to_plane(point: np.ndarray, plane_point: np.ndarray, 
                          plane_normal: np.ndarray) -> np.ndarray:
    """
    Project a point onto a plane.

    Args:
        point (np.ndarray): Point to project
        plane_point (np.ndarray): Point on the plane
        plane_normal (np.ndarray): Normal vector of the plane

    Returns:
        np.ndarray: Projected point on the plane
    """
    # Normalize the plane normal
    normal = normalize_vector(plane_normal)
    
    # Vector from plane_point to point
    vec_to_point = point - plane_point
    
    # Distance from point to plane along the normal direction
    distance = np.dot(vec_to_point, normal)
    
    # Subtract the normal component to get the projection
    projected_point = point - distance * normal
    
    return projected_point


def is_colinear(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray,
                tolerance: float = 1e-10) -> bool:
    """
    Check if three points are colinear.

    Args:
        p1, p2, p3 (np.ndarray): Three points
        tolerance (float): Tolerance for colinearity test

    Returns:
        bool: True if points are colinear
    """
    v1 = p2 - p1
    v2 = p3 - p1

    # For 2D points
    if len(p1) == 2:
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        return abs(cross) < tolerance

    # For 3D points
    cross = np.cross(v1, v2)
    cross_magnitude = np.linalg.norm(cross)
    return cross_magnitude < tolerance


def cross_product(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Calculate the cross product of two 3D vectors.

    Args:
        v1 (np.ndarray): First vector
        v2 (np.ndarray): Second vector

    Returns:
        np.ndarray: Cross product vector
    """
    return np.cross(v1, v2)


def compute_triangle_normal(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """
    Calculate the normal vector of a triangle.
    
    The normal points in the direction determined by the right-hand rule,
    moving from p1 to p2 to p3.

    Args:
        p1 (np.ndarray): First vertex of the triangle
        p2 (np.ndarray): Second vertex of the triangle
        p3 (np.ndarray): Third vertex of the triangle

    Returns:
        np.ndarray: Normalized normal vector
    """
    # Calculate two edges of the triangle
    edge1 = p2 - p1
    edge2 = p3 - p1
    
    # Calculate the cross product of the edges
    normal = np.cross(edge1, edge2)
    
    # Normalize the normal vector
    return normalize_vector(normal)


def compute_triangle_area(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    Calculate the area of a triangle.

    Args:
        p1 (np.ndarray): First vertex of the triangle
        p2 (np.ndarray): Second vertex of the triangle
        p3 (np.ndarray): Third vertex of the triangle

    Returns:
        float: Area of the triangle
    """
    # Calculate two edges of the triangle
    edge1 = p2 - p1
    edge2 = p3 - p1
    
    # Calculate the cross product of the edges
    cross = np.cross(edge1, edge2)
    
    # The area is half the magnitude of the cross product
    return np.linalg.norm(cross) / 2.0


def barycentric_coordinates(p: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """
    Calculate barycentric coordinates of a point with respect to a triangle.

    Args:
        p (np.ndarray): Point to calculate coordinates for
        p1 (np.ndarray): First vertex of the triangle
        p2 (np.ndarray): Second vertex of the triangle
        p3 (np.ndarray): Third vertex of the triangle

    Returns:
        np.ndarray: Barycentric coordinates [u, v, w] where u+v+w=1
    """
    # Create vectors
    v0 = p2 - p1
    v1 = p3 - p1
    v2 = p - p1
    
    # Compute dot products
    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d11 = np.dot(v1, v1)
    d20 = np.dot(v2, v0)
    d21 = np.dot(v2, v1)
    
    # Compute barycentric coordinates
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-10:
        # Degenerate triangle
        return np.array([0.0, 0.0, 0.0])
        
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    
    return np.array([u, v, w])


def point_in_triangle(p: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, 
                     include_boundary: bool = True, tolerance: float = 1e-10) -> bool:
    """
    Check if a point is inside a triangle.

    Args:
        p (np.ndarray): Point to check
        p1 (np.ndarray): First vertex of the triangle
        p2 (np.ndarray): Second vertex of the triangle
        p3 (np.ndarray): Third vertex of the triangle
        include_boundary (bool): Whether to include points on the boundary
        tolerance (float): Tolerance for floating point comparisons

    Returns:
        bool: True if the point is inside the triangle
    """
    # Calculate barycentric coordinates
    coords = barycentric_coordinates(p, p1, p2, p3)
    
    if include_boundary:
        # Point is inside or on the boundary if all coordinates are >= 0
        return bool(np.all(coords >= -tolerance))
    else:
        # Point is strictly inside if all coordinates are > 0
        return bool(np.all(coords > tolerance))


def dot_product(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate the dot product of two vectors.

    Args:
        v1 (np.ndarray): First vector
        v2 (np.ndarray): Second vector

    Returns:
        float: Dot product value
    """
    return np.dot(v1, v2)


def create_rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """
    Create a 3x3 rotation matrix for rotation around an axis.

    Args:
        axis (np.ndarray): Rotation axis (will be normalized)
        angle (float): Rotation angle in radians

    Returns:
        np.ndarray: 3x3 rotation matrix
    """
    # Normalize the axis
    axis = normalize_vector(axis)
    
    # Using Rodrigues' rotation formula
    a = np.cos(angle)
    b = 1.0 - a
    c = np.sin(angle)
    
    x, y, z = axis
    
    # Build the rotation matrix
    matrix = np.array([
        [a + b*x*x,    b*x*y - c*z,  b*x*z + c*y],
        [b*x*y + c*z,  a + b*y*y,    b*y*z - c*x],
        [b*x*z - c*y,  b*y*z + c*x,  a + b*z*z]
    ])
    
    return matrix


def create_translation_matrix(translation: np.ndarray) -> np.ndarray:
    """
    Create a 4x4 homogeneous transformation matrix for translation.

    Args:
        translation (np.ndarray): 3D translation vector [tx, ty, tz]

    Returns:
        np.ndarray: 4x4 homogeneous transformation matrix
    """
    if len(translation) != 3:
        raise ValueError("Translation vector must have exactly 3 components")
        
    # Create identity matrix
    matrix = np.eye(4)
    
    # Set translation components in the last column
    matrix[0, 3] = float(translation[0])
    matrix[1, 3] = float(translation[1])
    matrix[2, 3] = float(translation[2])
    
    return matrix


def create_scale_matrix(scale: Union[float, np.ndarray]) -> np.ndarray:
    """
    Create a 4x4 homogeneous transformation matrix for scaling.

    Args:
        scale: Either a single value for uniform scaling or a 3D vector
               [sx, sy, sz] for non-uniform scaling

    Returns:
        np.ndarray: 4x4 homogeneous transformation matrix
    """
    # Create identity matrix
    matrix = np.eye(4)
    
    # Uniform scaling case
    if isinstance(scale, (int, float)):
        matrix[0, 0] = float(scale)
        matrix[1, 1] = float(scale)
        matrix[2, 2] = float(scale)
    # Non-uniform scaling case
    else:
        if len(scale) != 3:
            raise ValueError("Scale vector must have exactly 3 components")
        matrix[0, 0] = float(scale[0])
        matrix[1, 1] = float(scale[1])
        matrix[2, 2] = float(scale[2])
    
    return matrix


def transform_points(points: np.ndarray, transform_matrix: np.ndarray) -> np.ndarray:
    """
    Apply a transformation matrix to a set of points.

    Args:
        points (np.ndarray): Array of points with shape (N, 3) or (N, 2)
        transform_matrix (np.ndarray): Transformation matrix with shape (3, 3), (3, 4), or (4, 4)

    Returns:
        np.ndarray: Transformed points with the same shape as input
    """
    # Check dimensions
    if len(points.shape) != 2:
        raise ValueError("Points must be a 2D array with shape (N, D)")
    
    point_dim = points.shape[1]
    matrix_shape = transform_matrix.shape
    
    # Handle 3D points with 4x4 homogeneous transformation
    if point_dim == 3 and matrix_shape == (4, 4):
        # Convert to homogeneous coordinates (add w=1)
        homogeneous_points = np.ones((len(points), 4))
        homogeneous_points[:, 0:3] = points
        
        # Apply transformation
        transformed = np.dot(homogeneous_points, transform_matrix.T)
        
        # Convert back to Cartesian coordinates (divide by w)
        w = transformed[:, 3:4]  # Keep this as a column vector for broadcasting
        mask = np.abs(w) > 1e-10  # Avoid division by zero
        result = np.zeros_like(points)
        
        # Only divide by w where w is non-zero
        if np.all(mask):
            result = transformed[:, 0:3] / w
        else:
            result[mask.flatten()] = transformed[mask.flatten(), 0:3] / w[mask]
            
        return result
    
    # Handle 2D points with 3x3 homogeneous transformation
    elif point_dim == 2 and matrix_shape == (3, 3):
        # Convert to homogeneous coordinates (add w=1)
        homogeneous_points = np.ones((len(points), 3))
        homogeneous_points[:, 0:2] = points
        
        # Apply transformation
        transformed = np.dot(homogeneous_points, transform_matrix.T)
        
        # Convert back to Cartesian coordinates (divide by w)
        w = transformed[:, 2:3]
        mask = np.abs(w) > 1e-10  # Avoid division by zero
        result = np.zeros_like(transformed[:, 0:2])
        result[mask.flatten()] = transformed[mask.flatten(), 0:2] / w[mask]
        return result
    
    # Handle 3D points with 3x3 rotation/scaling (no translation)
    elif point_dim == 3 and matrix_shape == (3, 3):
        return np.dot(points, transform_matrix.T)
    
    # Handle special case of 3x4 matrix (convert to 4x4)
    elif matrix_shape == (3, 4):
        full_matrix = np.eye(4)
        full_matrix[0:3, :] = transform_matrix
        return transform_points(points, full_matrix)
    
    else:
        raise ValueError(f"Unsupported combination: points shape {points.shape} with " 
                         f"transformation matrix shape {matrix_shape}")