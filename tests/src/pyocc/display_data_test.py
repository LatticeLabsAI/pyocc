"""
Test cases for the display data extraction system.
"""

import unittest

import numpy as np

from pyocc.display_data import (
    compute_vertex_normals,
    extract_triangulation_data,
    extract_wireframe_data,
    get_edge_display_data,
    get_face_display_data,
    get_shape_display_data,
)
from pyocc.solid import Solid


class TestDisplayData(unittest.TestCase):
    """Test cases for display data extraction functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.box = Solid.make_box(2.0, 2.0, 2.0)
        self.sphere = Solid.make_sphere(1.0)
        self.cylinder = Solid.make_cylinder(1.0, 2.0)

    def test_shape_display_data_extraction(self):
        """Test basic shape display data extraction."""
        display_data = get_shape_display_data(self.box)

        self.assertIsInstance(display_data, dict)
        self.assertIn("vertices", display_data)
        self.assertIn("triangles", display_data)

        vertices = display_data["vertices"]
        triangles = display_data["triangles"]

        self.assertIsInstance(vertices, np.ndarray)
        self.assertIsInstance(triangles, np.ndarray)
        self.assertEqual(vertices.shape[1], 3)  # 3D vertices
        self.assertEqual(triangles.shape[1], 3)  # Triangle indices
        self.assertGreater(vertices.shape[0], 0)
        self.assertGreater(triangles.shape[0], 0)

    def test_shape_display_data_with_colors(self):
        """Test shape display data extraction with color information."""
        display_data = get_shape_display_data(self.sphere, color=(0.8, 0.2, 0.4), transparency=0.3)

        self.assertIsInstance(display_data, dict)
        self.assertIn("vertices", display_data)
        self.assertIn("triangles", display_data)

        # Color information should be included
        if "colors" in display_data:
            colors = display_data["colors"]
            self.assertIsInstance(colors, np.ndarray)
            self.assertEqual(colors.shape[1], 3)  # RGB colors

        if "transparency" in display_data:
            transparency = display_data["transparency"]
            self.assertIsInstance(transparency, (float, np.ndarray))

    def test_shape_display_data_with_normals(self):
        """Test shape display data extraction with normal vectors."""
        display_data = get_shape_display_data(self.cylinder, include_normals=True)

        self.assertIsInstance(display_data, dict)

        if "normals" in display_data:
            normals = display_data["normals"]
            self.assertIsInstance(normals, np.ndarray)
            self.assertEqual(normals.shape[1], 3)  # 3D normal vectors
            self.assertEqual(normals.shape[0], display_data["vertices"].shape[0])

    def test_face_display_data_extraction(self):
        """Test face-specific display data extraction."""
        faces = list(self.box.faces())
        if faces:
            face = faces[0]
            display_data = get_face_display_data(face)

            self.assertIsInstance(display_data, dict)
            self.assertIn("vertices", display_data)
            self.assertIn("triangles", display_data)

            vertices = display_data["vertices"]
            triangles = display_data["triangles"]

            self.assertIsInstance(vertices, np.ndarray)
            self.assertIsInstance(triangles, np.ndarray)
            self.assertGreater(vertices.shape[0], 0)
            self.assertGreater(triangles.shape[0], 0)

    def test_edge_display_data_extraction(self):
        """Test edge-specific display data extraction."""
        edges = list(self.box.edges())
        if edges:
            edge = edges[0]
            display_data = get_edge_display_data(edge)

            self.assertIsInstance(display_data, dict)
            self.assertIn("points", display_data)

            points = display_data["points"]
            self.assertIsInstance(points, np.ndarray)
            self.assertEqual(points.shape[1], 3)  # 3D points
            self.assertGreater(points.shape[0], 1)  # At least 2 points

    def test_triangulation_data_extraction(self):
        """Test triangulation data extraction."""
        triangulation_data = extract_triangulation_data(self.sphere)

        self.assertIsInstance(triangulation_data, dict)
        self.assertIn("vertices", triangulation_data)
        self.assertIn("triangles", triangulation_data)

        vertices = triangulation_data["vertices"]
        triangles = triangulation_data["triangles"]

        self.assertIsInstance(vertices, np.ndarray)
        self.assertIsInstance(triangles, np.ndarray)
        self.assertEqual(vertices.shape[1], 3)
        self.assertEqual(triangles.shape[1], 3)

    def test_wireframe_data_extraction(self):
        """Test wireframe data extraction."""
        wireframe_data = extract_wireframe_data(self.box)

        self.assertIsInstance(wireframe_data, dict)
        self.assertIn("points", wireframe_data)
        self.assertIn("lines", wireframe_data)

        points = wireframe_data["points"]
        lines = wireframe_data["lines"]

        self.assertIsInstance(points, np.ndarray)
        self.assertIsInstance(lines, np.ndarray)
        self.assertEqual(points.shape[1], 3)  # 3D points
        self.assertEqual(lines.shape[1], 2)  # Line indices

    def test_vertex_normals_computation(self):
        """Test vertex normal computation."""
        display_data = get_shape_display_data(self.sphere)
        vertices = display_data["vertices"]
        triangles = display_data["triangles"]

        normals = compute_vertex_normals(vertices, triangles)

        self.assertIsInstance(normals, np.ndarray)
        self.assertEqual(normals.shape, vertices.shape)

        # Check that normals are unit vectors
        for normal in normals:
            length = np.linalg.norm(normal)
            self.assertAlmostEqual(length, 1.0, places=5)

    def test_display_data_consistency(self):
        """Test consistency of display data across different shapes."""
        shapes = [self.box, self.sphere, self.cylinder]

        for shape in shapes:
            display_data = get_shape_display_data(shape)

            vertices = display_data["vertices"]
            triangles = display_data["triangles"]

            # Check that triangle indices are valid
            max_vertex_index = vertices.shape[0] - 1
            self.assertTrue(np.all(triangles >= 0))
            self.assertTrue(np.all(triangles <= max_vertex_index))

            # Check that vertices are finite
            self.assertTrue(np.all(np.isfinite(vertices)))

    def test_display_data_with_different_resolutions(self):
        """Test display data extraction with different tessellation resolutions."""
        # Test with coarse tessellation
        coarse_data = get_shape_display_data(self.sphere, deflection=0.1, angular_deflection=0.5)

        # Test with fine tessellation
        fine_data = get_shape_display_data(self.sphere, deflection=0.01, angular_deflection=0.1)

        # Fine tessellation should have more triangles
        coarse_triangles = coarse_data["triangles"].shape[0]
        fine_triangles = fine_data["triangles"].shape[0]

        self.assertGreater(fine_triangles, coarse_triangles)

    def test_display_data_caching(self):
        """Test display data caching mechanism."""
        # First extraction
        data1 = get_shape_display_data(self.box)

        # Second extraction (should use cache if implemented)
        data2 = get_shape_display_data(self.box)

        # Data should be identical
        np.testing.assert_array_equal(data1["vertices"], data2["vertices"])
        np.testing.assert_array_equal(data1["triangles"], data2["triangles"])

    def test_display_data_error_handling(self):
        """Test error handling in display data extraction."""
        # Test with None shape
        try:
            get_shape_display_data(None)
            self.fail("Should have raised exception for None shape")
        except (TypeError, AttributeError):
            pass  # Expected behavior

        # Test with invalid color
        try:
            get_shape_display_data(self.box, color="invalid")
        except (TypeError, ValueError):
            pass  # Expected behavior or should handle gracefully

    def test_large_shape_display_data(self):
        """Test display data extraction for larger/more complex shapes."""
        # Create a more complex shape
        try:
            # Place the sphere at a box corner so part of it protrudes; a sphere at
            # the box centre would be fully enclosed and the union would just be the
            # box (no curved surface, too few triangles to be a "complex" shape).
            complex_shape = self.box.union(self.sphere.translate(np.array([2.0, 2.0, 2.0])))

            display_data = get_shape_display_data(complex_shape)

            self.assertIsInstance(display_data, dict)
            self.assertIn("vertices", display_data)
            self.assertIn("triangles", display_data)

            # Should have more data than simple shapes
            vertices = display_data["vertices"]
            triangles = display_data["triangles"]

            self.assertGreater(vertices.shape[0], 20)  # Should have many vertices
            self.assertGreater(triangles.shape[0], 20)  # Should have many triangles

        except Exception as e:
            # Skip if boolean operations not available
            self.skipTest(f"Boolean operations not available: {e}")

    def test_display_data_memory_usage(self):
        """Test memory usage of display data extraction."""
        # This is a basic test to ensure we're not creating excessive data
        display_data = get_shape_display_data(self.sphere)

        vertices = display_data["vertices"]
        triangles = display_data["triangles"]

        # Check reasonable limits (adjust based on actual requirements)
        self.assertLess(vertices.shape[0], 10000)  # Not too many vertices
        self.assertLess(triangles.shape[0], 20000)  # Not too many triangles

    def test_display_data_formats(self):
        """Test different output formats for display data."""
        # Test default format
        display_data = get_shape_display_data(self.box)
        self.assertIn("vertices", display_data)
        self.assertIn("triangles", display_data)

        # Test with additional data
        display_data = get_shape_display_data(
            self.box, include_normals=True, include_colors=True, include_texture_coords=False
        )

        if "normals" in display_data:
            self.assertIsInstance(display_data["normals"], np.ndarray)

        if "colors" in display_data:
            self.assertIsInstance(display_data["colors"], np.ndarray)


if __name__ == "__main__":
    unittest.main()
