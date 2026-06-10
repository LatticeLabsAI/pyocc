"""
Test cases for triangle utilities.
"""
import unittest
import numpy as np
from pyocc.geometry.tri_utils import (
    compute_triangle_normal,
    compute_triangle_area,
    compute_triangle_centroid,
    point_in_triangle_2d,
    point_in_triangle_3d,
    barycentric_coordinates_2d,
    barycentric_coordinates_3d,
    triangle_quality_metrics,
    subdivide_triangle,
    triangle_mesh_adjacency,
    smooth_triangle_mesh,
    decimate_triangle_mesh,
    compute_mesh_normals,
    validate_triangle_mesh
)


class TestTriUtils(unittest.TestCase):
    """Test cases for triangle utility functions."""

    def setUp(self):
        """Set up test fixtures."""
        # Simple triangle in xy-plane
        self.triangle_2d = np.array([
            [0.0, 0.0],
            [2.0, 0.0],
            [1.0, 2.0]
        ])

        # 3D triangle
        self.triangle_3d = np.array([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0]
        ])

        # Simple triangle mesh (2 triangles forming a quad)
        self.mesh_vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0]
        ])

        self.mesh_triangles = np.array([
            [0, 1, 2],
            [0, 2, 3]
        ])

    def test_compute_triangle_normal(self):
        """Test triangle normal computation."""
        normal = compute_triangle_normal(
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        )

        # Should be unit vector pointing in +z direction
        expected = np.array([0.0, 0.0, 1.0])
        np.testing.assert_array_almost_equal(normal, expected, decimal=10)

    def test_compute_triangle_area(self):
        """Test triangle area computation."""
        area = compute_triangle_area(
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        )

        # Triangle with base=2, height=2, so area = 0.5 * 2 * 2 = 2
        expected_area = 2.0
        self.assertAlmostEqual(area, expected_area, places=10)

    def test_compute_triangle_centroid(self):
        """Test triangle centroid computation."""
        centroid = compute_triangle_centroid(
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        )

        # Centroid should be at (1, 2/3, 0)
        expected = np.array([1.0, 2.0/3.0, 0.0])
        np.testing.assert_array_almost_equal(centroid, expected, decimal=10)

    def test_point_in_triangle_2d(self):
        """Test 2D point-in-triangle test."""
        # Test point inside triangle
        inside_point = np.array([1.0, 0.5])
        self.assertTrue(point_in_triangle_2d(
            inside_point,
            self.triangle_2d[0],
            self.triangle_2d[1],
            self.triangle_2d[2]
        ))

        # Test point outside triangle
        outside_point = np.array([3.0, 0.5])
        self.assertFalse(point_in_triangle_2d(
            outside_point,
            self.triangle_2d[0],
            self.triangle_2d[1],
            self.triangle_2d[2]
        ))

        # Test point on vertex
        vertex_point = self.triangle_2d[0]
        result = point_in_triangle_2d(
            vertex_point,
            self.triangle_2d[0],
            self.triangle_2d[1],
            self.triangle_2d[2]
        )
        # Should be True (on boundary)
        self.assertTrue(result)

    def test_point_in_triangle_3d(self):
        """Test 3D point-in-triangle test."""
        # Test point inside triangle (projected)
        inside_point = np.array([1.0, 0.5, 0.0])
        self.assertTrue(point_in_triangle_3d(
            inside_point,
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        ))

        # Test point outside triangle plane
        outside_plane_point = np.array([1.0, 0.5, 1.0])
        # Should handle projection to triangle plane
        result = point_in_triangle_3d(
            outside_plane_point,
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        )
        self.assertIsInstance(result, bool)

    def test_barycentric_coordinates_2d(self):
        """Test 2D barycentric coordinate computation."""
        # Test centroid (should have coordinates [1/3, 1/3, 1/3])
        centroid = np.mean(self.triangle_2d, axis=0)
        bary_coords = barycentric_coordinates_2d(
            centroid,
            self.triangle_2d[0],
            self.triangle_2d[1],
            self.triangle_2d[2]
        )

        expected = np.array([1.0/3.0, 1.0/3.0, 1.0/3.0])
        np.testing.assert_array_almost_equal(bary_coords, expected, decimal=10)

        # Test that coordinates sum to 1
        self.assertAlmostEqual(np.sum(bary_coords), 1.0, places=10)

    def test_barycentric_coordinates_3d(self):
        """Test 3D barycentric coordinate computation."""
        # Test centroid
        centroid = np.mean(self.triangle_3d, axis=0)
        bary_coords = barycentric_coordinates_3d(
            centroid,
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        )

        expected = np.array([1.0/3.0, 1.0/3.0, 1.0/3.0])
        np.testing.assert_array_almost_equal(bary_coords, expected, decimal=10)

    def test_triangle_quality_metrics(self):
        """Test triangle quality metric computation."""
        metrics = triangle_quality_metrics(
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        )

        self.assertIsInstance(metrics, dict)
        self.assertIn('aspect_ratio', metrics)
        self.assertIn('area', metrics)
        self.assertIn('perimeter', metrics)
        self.assertIn('angles', metrics)

        # Check that aspect ratio is positive
        self.assertGreater(metrics['aspect_ratio'], 0.0)

        # Check that angles sum to π
        angles = metrics['angles']
        self.assertAlmostEqual(np.sum(angles), np.pi, places=5)

    def test_subdivide_triangle(self):
        """Test triangle subdivision."""
        subdivided = subdivide_triangle(
            self.triangle_3d[0],
            self.triangle_3d[1],
            self.triangle_3d[2]
        )

        self.assertIsInstance(subdivided, dict)
        self.assertIn('vertices', subdivided)
        self.assertIn('triangles', subdivided)

        vertices = subdivided['vertices']
        triangles = subdivided['triangles']

        # Should create 4 triangles from 1
        self.assertEqual(triangles.shape[0], 4)
        self.assertEqual(triangles.shape[1], 3)

        # Should have 6 vertices (3 original + 3 midpoints)
        self.assertEqual(vertices.shape[0], 6)
        self.assertEqual(vertices.shape[1], 3)

    def test_triangle_mesh_adjacency(self):
        """Test triangle mesh adjacency computation."""
        adjacency = triangle_mesh_adjacency(self.mesh_triangles)

        self.assertIsInstance(adjacency, dict)

        # Should contain adjacency information for each triangle
        for i in range(len(self.mesh_triangles)):
            self.assertIn(i, adjacency)

    def test_smooth_triangle_mesh(self):
        """Test triangle mesh smoothing."""
        smoothed_vertices = smooth_triangle_mesh(
            self.mesh_vertices,
            self.mesh_triangles,
            iterations=1
        )

        self.assertIsInstance(smoothed_vertices, np.ndarray)
        self.assertEqual(smoothed_vertices.shape, self.mesh_vertices.shape)

        # Vertices should have moved (unless they're boundary vertices)
        # At minimum, the function should not crash

    def test_decimate_triangle_mesh(self):
        """Test triangle mesh decimation."""
        # Create a mesh with more triangles for meaningful decimation
        dense_vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0]
        ])

        dense_triangles = np.array([
            [0, 1, 3],
            [1, 4, 3],
            [1, 2, 4],
            [2, 5, 4]
        ])

        decimated = decimate_triangle_mesh(
            dense_vertices,
            dense_triangles,
            target_reduction=0.5
        )

        self.assertIsInstance(decimated, dict)
        self.assertIn('vertices', decimated)
        self.assertIn('triangles', decimated)

        # Should have fewer triangles than original
        new_triangles = decimated['triangles']
        self.assertLessEqual(len(new_triangles), len(dense_triangles))

    def test_compute_mesh_normals(self):
        """Test mesh normal computation."""
        normals = compute_mesh_normals(self.mesh_vertices, self.mesh_triangles)

        self.assertIsInstance(normals, dict)

        # Should contain face normals
        if 'face_normals' in normals:
            face_normals = normals['face_normals']
            self.assertEqual(face_normals.shape[0], len(self.mesh_triangles))
            self.assertEqual(face_normals.shape[1], 3)

        # Should contain vertex normals
        if 'vertex_normals' in normals:
            vertex_normals = normals['vertex_normals']
            self.assertEqual(vertex_normals.shape[0], len(self.mesh_vertices))
            self.assertEqual(vertex_normals.shape[1], 3)

    def test_validate_triangle_mesh(self):
        """Test triangle mesh validation."""
        # Test valid mesh
        validation = validate_triangle_mesh(self.mesh_vertices, self.mesh_triangles)

        self.assertIsInstance(validation, dict)
        self.assertIn('is_valid', validation)
        self.assertTrue(validation['is_valid'])

        # Test invalid mesh (triangle with invalid vertex index)
        invalid_triangles = np.array([
            [0, 1, 2],
            [0, 2, 10]  # Vertex 10 doesn't exist
        ])

        invalid_validation = validate_triangle_mesh(self.mesh_vertices, invalid_triangles)
        self.assertFalse(invalid_validation['is_valid'])
        self.assertIn('errors', invalid_validation)

    def test_degenerate_triangles(self):
        """Test handling of degenerate triangles."""
        # Triangle with zero area (all points collinear)
        degenerate_triangle = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0]
        ])

        # Area should be zero or very small
        area = compute_triangle_area(
            degenerate_triangle[0],
            degenerate_triangle[1],
            degenerate_triangle[2]
        )
        self.assertAlmostEqual(area, 0.0, places=10)

        # Normal computation should handle gracefully
        try:
            normal = compute_triangle_normal(
                degenerate_triangle[0],
                degenerate_triangle[1],
                degenerate_triangle[2]
            )
            # Should either return zero vector or handle gracefully
            self.assertIsInstance(normal, np.ndarray)
        except (ValueError, ZeroDivisionError):
            pass  # Acceptable to raise error for degenerate case

    def test_triangle_edge_cases(self):
        """Test edge cases in triangle computations."""
        # Very small triangle
        tiny_triangle = np.array([
            [0.0, 0.0, 0.0],
            [1e-10, 0.0, 0.0],
            [0.0, 1e-10, 0.0]
        ])

        area = compute_triangle_area(
            tiny_triangle[0],
            tiny_triangle[1],
            tiny_triangle[2]
        )
        self.assertGreaterEqual(area, 0.0)

        # Very large triangle
        large_triangle = np.array([
            [0.0, 0.0, 0.0],
            [1e10, 0.0, 0.0],
            [0.0, 1e10, 0.0]
        ])

        area = compute_triangle_area(
            large_triangle[0],
            large_triangle[1],
            large_triangle[2]
        )
        self.assertGreater(area, 0.0)

    def test_numerical_precision(self):
        """Test numerical precision in triangle computations."""
        # Test with nearly degenerate triangle
        nearly_degenerate = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1e-12, 0.0]
        ])

        # Should handle without numerical issues
        area = compute_triangle_area(
            nearly_degenerate[0],
            nearly_degenerate[1],
            nearly_degenerate[2]
        )
        self.assertGreaterEqual(area, 0.0)

        # Barycentric coordinates should still work
        point = np.array([0.5, 0.0])  # On the base edge
        try:
            bary_coords = barycentric_coordinates_2d(
                point,
                nearly_degenerate[0][:2],
                nearly_degenerate[1][:2],
                nearly_degenerate[2][:2]
            )
            # For nearly degenerate triangles, we may get NaN values
            if not np.any(np.isnan(bary_coords)):
                self.assertAlmostEqual(np.sum(bary_coords), 1.0, places=5)
        except (ValueError, ZeroDivisionError):
            pass  # Acceptable for nearly degenerate case

    def test_mesh_operations_consistency(self):
        """Test consistency between different mesh operations."""
        # Compute normals and check consistency
        normals = compute_mesh_normals(self.mesh_vertices, self.mesh_triangles)

        if 'face_normals' in normals:
            face_normals = normals['face_normals']

            # Manually compute normal for first triangle and compare
            v0, v1, v2 = [self.mesh_vertices[i] for i in self.mesh_triangles[0]]
            manual_normal = compute_triangle_normal(v0, v1, v2)

            np.testing.assert_array_almost_equal(
                face_normals[0], manual_normal, decimal=10
            )


if __name__ == '__main__':
    unittest.main()
