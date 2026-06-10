"""
Test cases for geometry utilities.
"""
import unittest
import numpy as np
from pyocc.geometry.geom_utils import (
    normalize_vector,
    cross_product,
    dot_product,
    vector_angle,
    point_distance,
    point_line_distance,
    point_plane_distance,
    project_point_to_line,
    project_point_to_plane,
    create_rotation_matrix,
    create_translation_matrix,
    create_scale_matrix,
    transform_points,
    compute_triangle_normal,
    compute_triangle_area,
    point_in_triangle,
    barycentric_coordinates
)


class TestGeomUtils(unittest.TestCase):
    """Test cases for geometric utility functions."""

    def test_normalize_vector(self):
        """Test vector normalization."""
        # Test 3D vector
        vector = np.array([3.0, 4.0, 0.0])
        normalized = normalize_vector(vector)
        expected = np.array([0.6, 0.8, 0.0])
        np.testing.assert_array_almost_equal(normalized, expected)

        # Test that normalized vector has unit length
        self.assertAlmostEqual(np.linalg.norm(normalized), 1.0, places=10)

        # Test zero vector
        zero_vector = np.array([0.0, 0.0, 0.0])
        normalized_zero = normalize_vector(zero_vector)
        self.assertTrue(np.allclose(normalized_zero, zero_vector))

    def test_cross_product(self):
        """Test cross product calculation."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        cross = cross_product(v1, v2)
        expected = np.array([0.0, 0.0, 1.0])
        np.testing.assert_array_almost_equal(cross, expected)

        # Test anti-commutativity
        cross_reversed = cross_product(v2, v1)
        np.testing.assert_array_almost_equal(cross_reversed, -expected)

    def test_dot_product(self):
        """Test dot product calculation."""
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = np.array([4.0, 5.0, 6.0])
        dot = dot_product(v1, v2)
        expected = 1*4 + 2*5 + 3*6  # 32
        self.assertAlmostEqual(dot, expected)

    def test_vector_angle(self):
        """Test angle calculation between vectors."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        angle = vector_angle(v1, v2)
        expected = np.pi / 2  # 90 degrees
        self.assertAlmostEqual(angle, expected, places=10)

        # Test parallel vectors
        parallel_angle = vector_angle(v1, v1)
        self.assertAlmostEqual(parallel_angle, 0.0, places=10)

        # Test anti-parallel vectors
        antiparallel_angle = vector_angle(v1, -v1)
        self.assertAlmostEqual(antiparallel_angle, np.pi, places=10)

    def test_point_distance(self):
        """Test distance calculation between points."""
        p1 = np.array([0.0, 0.0, 0.0])
        p2 = np.array([3.0, 4.0, 0.0])
        distance = point_distance(p1, p2)
        expected = 5.0  # 3-4-5 triangle
        self.assertAlmostEqual(distance, expected)

    def test_point_line_distance(self):
        """Test distance from point to line."""
        point = np.array([1.0, 2.0, 0.0])
        line_point = np.array([0.0, 0.0, 0.0])
        line_direction = np.array([1.0, 0.0, 0.0])

        distance = point_line_distance(point, line_point, line_direction)
        expected = 2.0  # Distance from (1,2,0) to x-axis
        self.assertAlmostEqual(distance, expected)

    def test_point_plane_distance(self):
        """Test distance from point to plane."""
        point = np.array([0.0, 0.0, 5.0])
        plane_point = np.array([0.0, 0.0, 0.0])
        plane_normal = np.array([0.0, 0.0, 1.0])

        distance = point_plane_distance(point, plane_point, plane_normal)
        expected = 5.0  # Distance from (0,0,5) to xy-plane
        self.assertAlmostEqual(distance, expected)

    def test_project_point_to_line(self):
        """Test point projection to line."""
        point = np.array([1.0, 2.0, 0.0])
        line_point = np.array([0.0, 0.0, 0.0])
        line_direction = np.array([1.0, 0.0, 0.0])

        projection = project_point_to_line(point, line_point, line_direction)
        expected = np.array([1.0, 0.0, 0.0])  # Projection onto x-axis
        np.testing.assert_array_almost_equal(projection, expected)

    def test_project_point_to_plane(self):
        """Test point projection to plane."""
        point = np.array([1.0, 2.0, 5.0])
        plane_point = np.array([0.0, 0.0, 0.0])
        plane_normal = np.array([0.0, 0.0, 1.0])

        projection = project_point_to_plane(point, plane_point, plane_normal)
        expected = np.array([1.0, 2.0, 0.0])  # Projection onto xy-plane
        np.testing.assert_array_almost_equal(projection, expected)

    def test_create_rotation_matrix(self):
        """Test rotation matrix creation."""
        # Test rotation around z-axis
        axis = np.array([0.0, 0.0, 1.0])
        angle = np.pi / 2  # 90 degrees
        matrix = create_rotation_matrix(axis, angle)

        # Test rotation of x-axis vector
        x_vector = np.array([1.0, 0.0, 0.0])
        rotated = matrix @ x_vector
        expected = np.array([0.0, 1.0, 0.0])  # Should become y-axis
        np.testing.assert_array_almost_equal(rotated, expected, decimal=10)

    def test_create_translation_matrix(self):
        """Test translation matrix creation."""
        translation = np.array([1.0, 2.0, 3.0])
        matrix = create_translation_matrix(translation)

        # Test translation of origin
        origin = np.array([0.0, 0.0, 0.0, 1.0])  # Homogeneous coordinates
        translated = matrix @ origin
        expected = np.array([1.0, 2.0, 3.0, 1.0])
        np.testing.assert_array_almost_equal(translated, expected)

    def test_create_scale_matrix(self):
        """Test scale matrix creation."""
        scale = np.array([2.0, 3.0, 4.0])
        matrix = create_scale_matrix(scale)

        # Test scaling of unit vector
        unit_vector = np.array([1.0, 1.0, 1.0])
        scaled = matrix[:3, :3] @ unit_vector
        expected = np.array([2.0, 3.0, 4.0])
        np.testing.assert_array_almost_equal(scaled, expected)

    def test_transform_points(self):
        """Test point transformation with matrices."""
        points = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])

        # Test translation
        translation = np.array([1.0, 2.0, 3.0])
        transform_matrix = create_translation_matrix(translation)
        transformed = transform_points(points, transform_matrix)

        expected = points + translation
        np.testing.assert_array_almost_equal(transformed, expected)

    def test_compute_triangle_normal(self):
        """Test triangle normal computation."""
        # Test simple triangle in xy-plane
        v1 = np.array([0.0, 0.0, 0.0])
        v2 = np.array([1.0, 0.0, 0.0])
        v3 = np.array([0.0, 1.0, 0.0])

        normal = compute_triangle_normal(v1, v2, v3)
        expected = np.array([0.0, 0.0, 1.0])  # Should point in z-direction
        np.testing.assert_array_almost_equal(normal, expected)

    def test_compute_triangle_area(self):
        """Test triangle area computation."""
        # Test right triangle
        v1 = np.array([0.0, 0.0, 0.0])
        v2 = np.array([3.0, 0.0, 0.0])
        v3 = np.array([0.0, 4.0, 0.0])

        area = compute_triangle_area(v1, v2, v3)
        expected = 6.0  # 0.5 * base * height = 0.5 * 3 * 4
        self.assertAlmostEqual(area, expected)

    def test_point_in_triangle(self):
        """Test point-in-triangle test."""
        # Define triangle vertices
        v1 = np.array([0.0, 0.0])
        v2 = np.array([2.0, 0.0])
        v3 = np.array([1.0, 2.0])

        # Test point inside triangle
        inside_point = np.array([1.0, 0.5])
        self.assertTrue(point_in_triangle(inside_point, v1, v2, v3))

        # Test point outside triangle
        outside_point = np.array([3.0, 0.5])
        self.assertFalse(point_in_triangle(outside_point, v1, v2, v3))

        # Test point on edge
        edge_point = np.array([1.0, 0.0])
        # This might be True or False depending on implementation
        result = point_in_triangle(edge_point, v1, v2, v3)
        self.assertIsInstance(result, bool)

    def test_barycentric_coordinates(self):
        """Test barycentric coordinate computation."""
        # Define triangle vertices
        v1 = np.array([0.0, 0.0])
        v2 = np.array([2.0, 0.0])
        v3 = np.array([1.0, 2.0])

        # Test centroid (should have coordinates [1/3, 1/3, 1/3])
        centroid = (v1 + v2 + v3) / 3.0
        bary_coords = barycentric_coordinates(centroid, v1, v2, v3)

        expected = np.array([1.0/3.0, 1.0/3.0, 1.0/3.0])
        np.testing.assert_array_almost_equal(bary_coords, expected, decimal=10)

        # Test that coordinates sum to 1
        self.assertAlmostEqual(np.sum(bary_coords), 1.0, places=10)

    def test_geometric_properties_edge_cases(self):
        """Test edge cases in geometric computations."""
        # Test with very small vectors
        tiny_vector = np.array([1e-10, 1e-10, 1e-10])
        normalized = normalize_vector(tiny_vector)
        # Should handle gracefully (either normalize or return zero)
        self.assertIsInstance(normalized, np.ndarray)

        # Test with very large vectors
        large_vector = np.array([1e10, 1e10, 1e10])
        normalized = normalize_vector(large_vector)
        self.assertAlmostEqual(np.linalg.norm(normalized), 1.0, places=5)

    def test_numerical_stability(self):
        """Test numerical stability of geometric operations."""
        # Test with nearly parallel vectors
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([1.0, 1e-10, 0.0])  # Nearly parallel

        angle = vector_angle(v1, v2)
        self.assertGreaterEqual(angle, 0.0)
        self.assertLessEqual(angle, np.pi)

        # Test cross product with nearly parallel vectors
        cross = cross_product(v1, v2)
        self.assertIsInstance(cross, np.ndarray)
        self.assertEqual(cross.shape, (3,))

    def test_matrix_operations(self):
        """Test matrix operation properties."""
        # Test that rotation matrices are orthogonal
        axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)  # Unit vector
        angle = np.pi / 4
        rot_matrix = create_rotation_matrix(axis, angle)

        # Check orthogonality: R * R^T = I
        identity = rot_matrix @ rot_matrix.T
        np.testing.assert_array_almost_equal(identity, np.eye(3), decimal=10)

        # Check determinant = 1
        det = np.linalg.det(rot_matrix)
        self.assertAlmostEqual(det, 1.0, places=10)

    def test_combined_transformations(self):
        """Test combining multiple transformations."""
        points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        # Combine rotation and translation
        rotation = create_rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi/2)
        translation = create_translation_matrix(np.array([1.0, 2.0, 3.0]))

        # Create homogeneous transformation matrix
        combined = translation @ np.vstack([
            np.hstack([rotation, np.zeros((3, 1))]),
            np.array([0, 0, 0, 1])
        ])

        transformed = transform_points(points, combined)

        # First point [1,0,0] -> rotate to [0,1,0] -> translate to [1,3,3]
        expected_first = np.array([1.0, 3.0, 3.0])
        np.testing.assert_array_almost_equal(transformed[0], expected_first)


if __name__ == '__main__':
    unittest.main()
