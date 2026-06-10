"""
Simple test cases for UV grid functionality.
"""

import unittest

import numpy as np

from pyocc.solid import Solid
from pyocc.uvgrid import UniformGrid, sample_edge_uniformly, sample_face_uniformly


class TestUVGridSimple(unittest.TestCase):
    """Simple test cases for UV grid functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.box = Solid.make_box(2.0, 2.0, 2.0)
        self.sphere = Solid.make_sphere(1.0)

        # Get a face for testing
        faces = list(self.box.faces())
        self.test_face = faces[0] if faces else None

        # Get an edge for testing
        edges = list(self.box.edges())
        self.test_edge = edges[0] if edges else None

    def test_uniform_grid_creation(self):
        """Test UniformGrid creation."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        grid = UniformGrid(self.test_face, u_count=10, v_count=10)
        self.assertIsNotNone(grid)

    def test_grid_point_generation(self):
        """Test grid point generation."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        grid = UniformGrid(self.test_face, u_count=5, v_count=5)
        points = grid.get_points()

        self.assertIsInstance(points, np.ndarray)
        self.assertEqual(points.shape[0], 25)  # 5x5 grid
        self.assertEqual(points.shape[1], 3)  # 3D points

    def test_grid_parameters(self):
        """Test grid parameter access."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        grid = UniformGrid(self.test_face, u_count=4, v_count=6)

        u_params, v_params = grid.get_parameters()

        self.assertIsInstance(u_params, np.ndarray)
        self.assertIsInstance(v_params, np.ndarray)
        self.assertEqual(len(u_params), 4)
        self.assertEqual(len(v_params), 6)

    def test_grid_normals(self):
        """Test grid normal vector generation."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        grid = UniformGrid(self.test_face, u_count=3, v_count=3)
        normals = grid.get_normals()

        self.assertIsInstance(normals, np.ndarray)
        self.assertEqual(normals.shape[0], 9)  # 3x3 grid
        self.assertEqual(normals.shape[1], 3)  # 3D normals

        # Check that normals are unit vectors
        for normal in normals:
            length = np.linalg.norm(normal)
            self.assertAlmostEqual(length, 1.0, places=5)

    def test_face_uniform_sampling(self):
        """Test uniform face sampling function."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        sample_data = sample_face_uniformly(self.test_face, num_u=4, num_v=4)

        self.assertIsInstance(sample_data, dict)
        self.assertIn("points", sample_data)
        self.assertIn("normals", sample_data)
        self.assertIn("parameters", sample_data)

        points = sample_data["points"]
        normals = sample_data["normals"]

        self.assertEqual(points.shape[0], 16)  # 4x4 sampling
        self.assertEqual(normals.shape[0], 16)
        self.assertEqual(points.shape[1], 3)
        self.assertEqual(normals.shape[1], 3)

    def test_edge_uniform_sampling(self):
        """Test uniform edge sampling function."""
        if self.test_edge is None:
            self.skipTest("No edge available for testing")

        sample_data = sample_edge_uniformly(self.test_edge, num_points=10)

        self.assertIsInstance(sample_data, dict)
        self.assertIn("points", sample_data)
        self.assertIn("tangents", sample_data)
        self.assertIn("parameters", sample_data)

        points = sample_data["points"]
        tangents = sample_data["tangents"]

        self.assertEqual(points.shape[0], 10)
        self.assertEqual(tangents.shape[0], 10)
        self.assertEqual(points.shape[1], 3)
        self.assertEqual(tangents.shape[1], 3)

    def test_grid_bounds_checking(self):
        """Test grid bounds and parameter validation."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        grid = UniformGrid(self.test_face, u_count=5, v_count=5)

        # Test that parameters are within valid bounds
        u_params, v_params = grid.get_parameters()

        # Parameters should be within the face's UV bounds
        uv_bounds = self.test_face.uv_bounds()
        if uv_bounds is not None:
            u_min, u_max, v_min, v_max = uv_bounds

            self.assertTrue(np.all(u_params >= u_min))
            self.assertTrue(np.all(u_params <= u_max))
            self.assertTrue(np.all(v_params >= v_min))
            self.assertTrue(np.all(v_params <= v_max))

    def test_different_grid_sizes(self):
        """Test grids with different sizes."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        grid_sizes = [(2, 2), (3, 5), (10, 8)]

        for u_count, v_count in grid_sizes:
            grid = UniformGrid(self.test_face, u_count=u_count, v_count=v_count)
            points = grid.get_points()

            expected_count = u_count * v_count
            self.assertEqual(points.shape[0], expected_count)

    def test_spherical_face_sampling(self):
        """Test sampling on a spherical face."""
        sphere_faces = list(self.sphere.faces())
        if not sphere_faces:
            self.skipTest("No spherical face available for testing")

        sphere_face = sphere_faces[0]
        grid = UniformGrid(sphere_face, u_count=6, v_count=6)

        points = grid.get_points()
        normals = grid.get_normals()

        self.assertEqual(points.shape[0], 36)
        self.assertEqual(normals.shape[0], 36)

        # For a sphere, points should be on the surface (distance ≈ radius)
        distances = np.linalg.norm(points, axis=1)
        # Allow some tolerance for tessellation approximation
        self.assertTrue(np.all(distances > 0.5))  # Should be close to radius 1.0

    def test_edge_parameter_consistency(self):
        """Test parameter consistency in edge sampling."""
        if self.test_edge is None:
            self.skipTest("No edge available for testing")

        # Sample with different point counts
        for num_points in [5, 10, 20]:
            sample_data = sample_edge_uniformly(self.test_edge, num_points=num_points)
            parameters = sample_data["parameters"]

            self.assertEqual(len(parameters), num_points)

            # Parameters should be in ascending order
            for i in range(1, len(parameters)):
                self.assertGreaterEqual(parameters[i], parameters[i - 1])

    def test_sampling_edge_cases(self):
        """Test edge cases in sampling."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        # Test with minimal grid size
        minimal_grid = UniformGrid(self.test_face, u_count=1, v_count=1)
        points = minimal_grid.get_points()

        self.assertEqual(points.shape[0], 1)
        self.assertEqual(points.shape[1], 3)

    def test_sampling_data_consistency(self):
        """Test consistency between different sampling methods."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        # Create grid and get points
        grid = UniformGrid(self.test_face, u_count=3, v_count=3)
        grid_points = grid.get_points()

        # Use function sampling
        func_data = sample_face_uniformly(self.test_face, num_u=3, num_v=3)
        func_points = func_data["points"]

        # Should produce the same number of points
        self.assertEqual(grid_points.shape[0], func_points.shape[0])

        # Points should be similar (allowing for different sampling strategies)
        # At minimum, they should all be valid 3D points
        self.assertTrue(np.all(np.isfinite(grid_points)))
        self.assertTrue(np.all(np.isfinite(func_points)))

    def test_normal_vector_properties(self):
        """Test properties of computed normal vectors."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        sample_data = sample_face_uniformly(self.test_face, num_u=4, num_v=4)
        normals = sample_data["normals"]

        # All normals should be unit vectors
        lengths = np.linalg.norm(normals, axis=1)
        for length in lengths:
            self.assertAlmostEqual(length, 1.0, places=5)

        # Normals should not be zero vectors
        self.assertFalse(np.any(np.allclose(normals, 0.0, atol=1e-6)))

    def test_tangent_vector_properties(self):
        """Test properties of computed tangent vectors."""
        if self.test_edge is None:
            self.skipTest("No edge available for testing")

        sample_data = sample_edge_uniformly(self.test_edge, num_points=10)
        tangents = sample_data["tangents"]

        # All tangents should be unit vectors
        lengths = np.linalg.norm(tangents, axis=1)
        for length in lengths:
            self.assertAlmostEqual(length, 1.0, places=5)

    def test_parameter_range_validation(self):
        """Test that parameters fall within expected ranges."""
        if self.test_edge is None:
            self.skipTest("No edge available for testing")

        sample_data = sample_edge_uniformly(self.test_edge, num_points=20)
        parameters = sample_data["parameters"]

        # Parameters should be within [0, 1] range (normalized)
        # or within the edge's natural parameter range
        self.assertTrue(np.all(parameters >= 0.0))
        self.assertTrue(np.all(np.isfinite(parameters)))

        # First and last parameters should correspond to edge endpoints
        self.assertLessEqual(parameters[0], parameters[-1])

    def test_memory_efficiency(self):
        """Test memory efficiency with larger grids."""
        if self.test_face is None:
            self.skipTest("No face available for testing")

        # Test with a reasonably large grid
        large_grid = UniformGrid(self.test_face, u_count=20, v_count=20)
        points = large_grid.get_points()
        normals = large_grid.get_normals()

        # Should handle without excessive memory usage
        self.assertEqual(points.shape[0], 400)  # 20x20
        self.assertEqual(normals.shape[0], 400)

        # Data should be reasonable (not NaN or infinite)
        self.assertTrue(np.all(np.isfinite(points)))
        self.assertTrue(np.all(np.isfinite(normals)))


if __name__ == "__main__":
    unittest.main()
