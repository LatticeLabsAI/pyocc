"""
UV Grid implementation for pyocc.

This module provides functions for creating parametric UV grids on faces and edges,
following a similar approach to occwl but adapted for pyocc.
"""
import numpy as np
from .face import Face
from .edge import Edge


def _uvgrid_reverse_u(grid):
    """Reverse the U direction of a UV grid."""
    return grid[::-1, :, :]


def _ugrid_reverse_u(grid):
    """Reverse the U direction of a U grid."""
    return grid[::-1, :]


def uvgrid(face, num_u=10, num_v=10, uvs=False, method="point", reverse_order_with_face=True):
    """
    Creates a 2D UV-grid of samples from the given face.

    Args:
        face (pyocc.face.Face): A B-rep face
        num_u (int): Number of samples along u-direction. Defaults to 10.
        num_v (int): Number of samples along v-direction. Defaults to 10.
        uvs (bool): Return the surface UVs where quantities are evaluated. Defaults to False.
        method (str): Name of the method in the pyocc.face.Face object to be called
                      (the method has to accept the uv value as argument). Defaults to "point".
        reverse_order_with_face (bool): Reverse grid order if face is reversed. Defaults to True.

    Returns:
        np.ndarray: 2D array of quantity evaluated on the face geometry
        np.ndarray (optional): 2D array of uv-values where evaluation was done (if uvs=True)
    """
    assert isinstance(face, Face), "Expected a Face object"
    assert num_u >= 2, "num_u must be at least 2"
    assert num_v >= 2, "num_v must be at least 2"

    uv_bounds = face.uv_bounds()

    # Get the method from the face object
    fn = getattr(face, method)

    uvgrid_data = []
    uv_values = np.zeros((num_u, num_v, 2), dtype=np.float32)

    # Check if we can get a valid surface
    try:
        surface = face.surface()
        if surface is None:
            # Can't get a surface for this face
            if uvs:
                return None, uv_values
            return None
    except:
        # Can't get a surface for this face
        if uvs:
            return None, uv_values
        return None

    # Generate grid points
    for i in range(num_u):
        u = uv_bounds.min[0] + (uv_bounds.max[0] - uv_bounds.min[0]) * (float(i) / (num_u - 1))
        for j in range(num_v):
            v = uv_bounds.min[1] + (uv_bounds.max[1] - uv_bounds.min[1]) * (float(j) / (num_v - 1))
            uv = np.array([u, v])
            uv_values[i, j] = uv

            try:
                val = fn(uv)
                uvgrid_data.append(val)
            except:
                # If evaluation fails, append None or a default value
                if method == "point":
                    uvgrid_data.append(np.array([0.0, 0.0, 0.0]))
                elif method == "normal":
                    uvgrid_data.append(np.array([0.0, 0.0, 1.0]))
                else:
                    uvgrid_data.append(None)

    uvgrid_array = np.asarray(uvgrid_data).reshape((num_u, num_v, -1))

    # Handle face reversal
    if reverse_order_with_face:
        try:
            if face.reversed():
                uvgrid_array = _uvgrid_reverse_u(uvgrid_array)
                uv_values = _uvgrid_reverse_u(uv_values)
        except:
            # If we can't determine if face is reversed, continue without reversal
            pass

    if uvs:
        return uvgrid_array, uv_values
    return uvgrid_array


def ugrid(edge, num_u=10, us=False, method="point", reverse_order_with_edge=True):
    """
    Creates a 1D U-grid of samples from the given edge.

    Args:
        edge (pyocc.edge.Edge): A B-rep edge
        num_u (int): Number of samples along the curve. Defaults to 10.
        us (bool): Return the u values at which the quantity were evaluated. Defaults to False.
        method (str): Name of the method in the pyocc.edge.Edge object to be called
                      (the method has to accept the u value as argument). Defaults to "point".
        reverse_order_with_edge (bool): Reverse grid order if edge is reversed. Defaults to True.

    Returns:
        np.ndarray: 1D array of quantity evaluated on the edge geometry
        np.ndarray (optional): 1D array of u-values where evaluation was done (if us=True)
    """
    assert isinstance(edge, Edge), "Expected an Edge object"
    assert num_u >= 2, "num_u must be at least 2"

    ugrid_data = []
    u_values = np.zeros((num_u), dtype=np.float32)

    # Check if we can get a valid curve
    try:
        curve = edge.curve()
        if curve is None:
            # Can't get a curve for this edge
            if us:
                return None, u_values
            return None
    except:
        # Can't get a curve for this edge
        if us:
            return None, u_values
        return None

    # Get parameter bounds
    u_bounds = edge.u_bounds()

    # Get the method from the edge object
    fn = getattr(edge, method)

    # Generate grid points
    for i in range(num_u):
        u = u_bounds.interpolate(float(i) / (num_u - 1))
        u_values[i] = u

        try:
            val = fn(u)
            ugrid_data.append(val)
        except:
            # If evaluation fails, append None or a default value
            if method == "point":
                ugrid_data.append(np.array([0.0, 0.0, 0.0]))
            elif method == "tangent":
                ugrid_data.append(np.array([1.0, 0.0, 0.0]))
            else:
                ugrid_data.append(None)

    ugrid_array = np.asarray(ugrid_data).reshape((num_u, -1))

    # Handle edge reversal
    if reverse_order_with_edge:
        try:
            if edge.reversed():
                ugrid_array = _ugrid_reverse_u(ugrid_array)
                u_values = u_values[::-1]
        except:
            # If we can't determine if edge is reversed, continue without reversal
            pass

    if us:
        return ugrid_array, u_values
    return ugrid_array


def uvgrid_points(face, num_u=10, num_v=10, **kwargs):
    """
    Convenience function to get a grid of 3D points on a face.

    Args:
        face (pyocc.face.Face): A B-rep face
        num_u (int): Number of samples along u-direction. Defaults to 10.
        num_v (int): Number of samples along v-direction. Defaults to 10.
        **kwargs: Additional arguments passed to uvgrid()

    Returns:
        np.ndarray: 2D array of 3D points [num_u, num_v, 3]
    """
    return uvgrid(face, num_u, num_v, method="point", **kwargs)


def uvgrid_normals(face, num_u=10, num_v=10, **kwargs):
    """
    Convenience function to get a grid of normal vectors on a face.

    Args:
        face (pyocc.face.Face): A B-rep face
        num_u (int): Number of samples along u-direction. Defaults to 10.
        num_v (int): Number of samples along v-direction. Defaults to 10.
        **kwargs: Additional arguments passed to uvgrid()

    Returns:
        np.ndarray: 2D array of normal vectors [num_u, num_v, 3]
    """
    return uvgrid(face, num_u, num_v, method="normal", **kwargs)


def ugrid_points(edge, num_u=10, **kwargs):
    """
    Convenience function to get a grid of 3D points on an edge.

    Args:
        edge (pyocc.edge.Edge): A B-rep edge
        num_u (int): Number of samples along the curve. Defaults to 10.
        **kwargs: Additional arguments passed to ugrid()

    Returns:
        np.ndarray: 1D array of 3D points [num_u, 3]
    """
    return ugrid(edge, num_u, method="point", **kwargs)


def ugrid_tangents(edge, num_u=10, **kwargs):
    """
    Convenience function to get a grid of tangent vectors on an edge.

    Args:
        edge (pyocc.edge.Edge): A B-rep edge
        num_u (int): Number of samples along the curve. Defaults to 10.
        **kwargs: Additional arguments passed to ugrid()

    Returns:
        np.ndarray: 1D array of tangent vectors [num_u, 3]
    """
    return ugrid(edge, num_u, method="tangent", **kwargs)
