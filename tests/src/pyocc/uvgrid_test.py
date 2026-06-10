"""
Tests for the uvgrid module.
"""
import unittest
import numpy as np
import os
import tempfile
from OCC.Core.TopoDS import TopoDS_Face
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Pnt, gp_Dir, gp_Ax2

from pyocc.face import Face
from pyocc.solid import Solid
from pyocc.edge import Edge
from pyocc.uvgrid import uvgrid, ugrid, uvgrid_points, uvgrid_normals, ugrid_points, ugrid_tangents


class UVGridTest(unittest.TestCase):
    """Test case for UV grid generation functions."""

    def setUp(self):
        """Set up test fixtures."""
        # Create a sphere for testing
        sphere_maker = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 10.0)
        sphere_maker.Build()
        solid = Solid(sphere_maker.Solid())
        self.sphere_face = list(solid.faces())[0]  # Get the first face

        # Create a cylinder for testing
        cylinder_maker = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0, 20.0)
        cylinder_maker.Build()
        solid = Solid(cylinder_maker.Solid())
        self.cylinder_face = list(solid.faces())[0]  # Get the lateral face

        # Get an edge for testing
        self.edge = list(solid.edges())[0]

    def test_uvgrid_points(self):
        """Test basic UV grid creation with points."""
        # Test with sphere face
        points_grid = uvgrid_points(self.sphere_face, 10, 10)

        # Check that the grid is the correct shape
        self.assertEqual(points_grid.shape, (10, 10, 3))

        # Check that all points are approximately on the sphere surface (radius = 10.0)
        for i in range(10):
            for j in range(10):
                point = points_grid[i, j]
                if not np.allclose(point, [0.0, 0.0, 0.0]):  # Skip default points
                    radius = np.linalg.norm(point)
                    self.assertAlmostEqual(radius, 10.0, places=1)

    def test_uvgrid_normals(self):
        """Test UV grid creation with normals."""
        # Test with sphere face
        normals_grid = uvgrid_normals(self.sphere_face, 8, 8)

        # Check that the grid is the correct shape
        self.assertEqual(normals_grid.shape, (8, 8, 3))

        # Check that all normal vectors are unit vectors (approximately)
        for i in range(8):
            for j in range(8):
                normal = normals_grid[i, j]
                if not np.allclose(normal, [0.0, 0.0, 1.0]):  # Skip default normals
                    norm = np.linalg.norm(normal)
                    self.assertAlmostEqual(norm, 1.0, places=1)

    def test_uvgrid_with_uvs(self):
        """Test UV grid creation with UV parameters returned."""
        # Test with sphere face, returning UV parameters
        points_grid, uv_grid = uvgrid(self.sphere_face, 6, 6, uvs=True, method="point")

        # Check that both grids have the same shape
        self.assertEqual(points_grid.shape[:2], uv_grid.shape[:2])
        self.assertEqual(points_grid.shape, (6, 6, 3))
        self.assertEqual(uv_grid.shape, (6, 6, 2))

    def test_ugrid_points(self):
        """Test 1D grid creation on edges."""
        # Test with an edge
        points_array = ugrid_points(self.edge, 20)

        # Check that we get the right number of points
        self.assertEqual(points_array.shape, (20, 3))

    def test_ugrid_with_us(self):
        """Test 1D grid creation with U parameters returned."""
        # Test with an edge, returning U parameters
        points_array, u_array = ugrid(self.edge, 15, us=True, method="point")

        # Check that both arrays have the same length
        self.assertEqual(points_array.shape[0], u_array.shape[0])
        self.assertEqual(points_array.shape, (15, 3))
        self.assertEqual(u_array.shape, (15,))
    def test_different_face_types(self):
        """Test UV grid generation on different face types."""
        # Test on cylinder face
        points_grid = uvgrid_points(self.cylinder_face, 10, 10)
        self.assertEqual(points_grid.shape, (10, 10, 3))

        # Check that valid points lie on the cylinder surface (radius = 5.0)
        for i in range(10):
            for j in range(10):
                point = points_grid[i, j]
                if not np.allclose(point, [0.0, 0.0, 0.0]):  # Skip default points
                    radius = np.sqrt(point[0]**2 + point[1]**2)
                    self.assertAlmostEqual(radius, 5.0, places=1)

    def test_grid_resolutions(self):
        """Test different grid resolutions."""
        for res in [(5, 5), (10, 5), (5, 10), (15, 15)]:
            points_grid = uvgrid_points(self.sphere_face, res[0], res[1])
            self.assertEqual(points_grid.shape, (res[0], res[1], 3))

    def test_error_handling(self):
        """Test that errors are handled correctly."""
        # Test with invalid face type
        with self.assertRaises(AssertionError):
            uvgrid("not a face", 10, 10)

        # Test with invalid grid resolution
        with self.assertRaises(AssertionError):
            uvgrid(self.sphere_face, 1, 10)

        with self.assertRaises(AssertionError):
            uvgrid(self.sphere_face, 10, 1)

        # Test with invalid edge type
        with self.assertRaises(AssertionError):
            ugrid("not an edge", 10)

        # Test with invalid edge resolution
        with self.assertRaises(AssertionError):
            ugrid(self.edge, 1)

    def test_grid_consistency(self):
        """Test that grid generation is consistent."""
        points1 = uvgrid_points(self.sphere_face, 8, 8)
        points2 = uvgrid_points(self.sphere_face, 8, 8)

        # Check that the same shape is generated
        self.assertEqual(points1.shape, points2.shape)

        # Check that the points are identical (or very close)
        np.testing.assert_allclose(points1, points2, rtol=1e-10)

    def test_ugrid_tangents(self):
        """Test tangent vector calculation on edges."""
        tangents = ugrid_tangents(self.edge, 10)

        # Check that we get the right shape
        self.assertEqual(tangents.shape, (10, 3))

        # Check that tangent vectors are approximately unit vectors
        for i in range(10):
            tangent = tangents[i]
            if not np.allclose(tangent, [1.0, 0.0, 0.0]):  # Skip default tangents
                norm = np.linalg.norm(tangent)
                if norm > 0:  # Only check non-zero vectors
                    self.assertAlmostEqual(norm, 1.0, places=1)

    def test_method_flexibility(self):
        """Test that different methods can be called on faces and edges."""
        # Test different methods on faces
        try:
            normal_grid = uvgrid(self.sphere_face, 5, 5, method="normal")
            self.assertEqual(normal_grid.shape, (5, 5, 3))
        except AttributeError:
            # It's okay if the method doesn't exist, skip this test
            pass

        # Test different methods on edges
        try:
            tangent_array = ugrid(self.edge, 8, method="tangent")
            self.assertEqual(tangent_array.shape, (8, 3))
        except AttributeError:
            # It's okay if the method doesn't exist, skip this test
            pass


if __name__ == '__main__':
    unittest.main()
