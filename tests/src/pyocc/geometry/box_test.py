"""
Test suite for the Box class.
"""

import unittest

import numpy as np

from pyocc.geometry.box import Box
from pyocc.geometry.interval import Interval


class BoxTest(unittest.TestCase):
    """Test suite for the Box class."""

    def test_constructor(self):
        """Test the Box constructor."""
        # Default constructor should create invalid box
        box1 = Box()
        self.assertFalse(box1.is_valid())

        # Test with proper min/max points
        min_pt = np.array([1.0, 2.0, 3.0])
        max_pt = np.array([4.0, 5.0, 6.0])
        box2 = Box(min_pt, max_pt)

        np.testing.assert_array_equal(box2.min, min_pt)
        np.testing.assert_array_equal(box2.max, max_pt)
        self.assertTrue(box2.is_valid())

        # Test with reversed min/max (should auto-correct)
        box3 = Box(max_pt, min_pt)
        np.testing.assert_array_equal(box3.min, min_pt)
        np.testing.assert_array_equal(box3.max, max_pt)

    def test_from_points(self):
        """Test creating a box from a set of points."""
        points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.5, 1.5, 2.5],
        ]

        box = Box.from_points(points)
        np.testing.assert_array_equal(box.min, [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(box.max, [1.0, 2.0, 3.0])

        # Empty points list should return invalid box
        empty_box = Box.from_points([])
        self.assertFalse(empty_box.is_valid())

    def test_from_intervals(self):
        """Test creating a box from intervals."""
        x_interval = Interval(1.0, 4.0)
        y_interval = Interval(2.0, 5.0)
        z_interval = Interval(3.0, 6.0)

        box = Box.from_intervals(x_interval, y_interval, z_interval)
        np.testing.assert_array_equal(box.min, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(box.max, [4.0, 5.0, 6.0])

    def test_properties(self):
        """Test basic box properties."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 6.0, 8.0]))

        # Test center
        np.testing.assert_array_equal(box.center(), [2.5, 4.0, 5.5])

        # Test size
        np.testing.assert_array_equal(box.size(), [3.0, 4.0, 5.0])

        # Test diagonal length
        self.assertAlmostEqual(box.diagonal_length(), np.sqrt(3**2 + 4**2 + 5**2))

        # Test volume
        self.assertEqual(box.volume(), 3.0 * 4.0 * 5.0)

        # Test surface area
        self.assertEqual(box.surface_area(), 2.0 * (3.0 * 4.0 + 3.0 * 5.0 + 4.0 * 5.0))

        # Test intervals
        self.assertEqual(box.x_interval().a, 1.0)
        self.assertEqual(box.x_interval().b, 4.0)
        self.assertEqual(box.y_interval().a, 2.0)
        self.assertEqual(box.y_interval().b, 6.0)
        self.assertEqual(box.z_interval().a, 3.0)
        self.assertEqual(box.z_interval().b, 8.0)

    def test_corners(self):
        """Test retrieving box corners."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        corners = box.corners()

        expected_corners = np.array(
            [
                [1.0, 2.0, 3.0],  # min corner
                [4.0, 2.0, 3.0],
                [4.0, 5.0, 3.0],
                [1.0, 5.0, 3.0],
                [1.0, 2.0, 6.0],
                [4.0, 2.0, 6.0],
                [4.0, 5.0, 6.0],  # max corner
                [1.0, 5.0, 6.0],
            ]
        )

        np.testing.assert_array_equal(corners, expected_corners)

        # Test invalid box
        invalid_box = Box()
        np.testing.assert_array_equal(invalid_box.corners(), np.zeros((8, 3)))

    def test_scale(self):
        """Test scaling the box."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([3.0, 4.0, 5.0]))

        # Test uniform scaling
        scaled_box = box.scale(2.0)
        np.testing.assert_array_equal(scaled_box.min, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(scaled_box.max, [4.0, 5.0, 6.0])

        # Test non-uniform scaling
        scaled_box2 = box.scale([0.5, 1.0, 2.0])
        np.testing.assert_array_almost_equal(scaled_box2.min, [1.5, 2.0, 2.0])
        np.testing.assert_array_almost_equal(scaled_box2.max, [2.5, 4.0, 6.0])

    def test_expand(self):
        """Test expanding the box."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))

        expanded = box.expand(2.0)
        np.testing.assert_array_equal(expanded.min, [-1.0, 0.0, 1.0])
        np.testing.assert_array_equal(expanded.max, [6.0, 7.0, 8.0])

    def test_contains_point(self):
        """Test point containment."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))

        # Test points inside
        self.assertTrue(box.contains_point([2.0, 3.0, 4.0]))
        self.assertTrue(box.contains_point([1.0, 2.0, 3.0]))  # min corner
        self.assertTrue(box.contains_point([4.0, 5.0, 6.0]))  # max corner

        # Test points outside
        self.assertFalse(box.contains_point([0.9, 3.0, 4.0]))
        self.assertFalse(box.contains_point([2.0, 1.9, 4.0]))
        self.assertFalse(box.contains_point([2.0, 3.0, 6.1]))

        # Test with tolerance
        self.assertTrue(box.contains_point([0.99, 3.0, 4.0], tol=0.02))
        self.assertTrue(box.contains_point([4.01, 3.0, 4.0], tol=0.02))

    def test_contains_box(self):
        """Test box containment."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))

        # Test contained boxes
        self.assertTrue(box.contains_box(Box(np.array([2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0]))))
        self.assertTrue(box.contains_box(box))  # box contains itself

        # Test boxes that stick out
        self.assertFalse(
            box.contains_box(Box(np.array([0.5, 3.0, 4.0]), np.array([3.0, 4.0, 5.0])))
        )
        self.assertFalse(
            box.contains_box(Box(np.array([2.0, 3.0, 4.0]), np.array([4.5, 4.0, 5.0])))
        )

    def test_intersects(self):
        """Test box intersection detection."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))

        # Test boxes that intersect
        self.assertTrue(
            box.intersects(Box(np.array([0.0, 1.0, 2.0]), np.array([2.0, 3.0, 4.0])))
        )  # overlap
        self.assertTrue(
            box.intersects(Box(np.array([2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0])))
        )  # contained
        self.assertTrue(box.intersects(box))  # self-intersection

        # Test boxes that don't intersect
        self.assertFalse(box.intersects(Box(np.array([5.0, 6.0, 7.0]), np.array([8.0, 9.0, 10.0]))))

    def test_union(self):
        """Test box union."""
        box1 = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        box2 = Box(np.array([3.0, 4.0, 5.0]), np.array([6.0, 7.0, 8.0]))

        union = box1.union(box2)
        np.testing.assert_array_equal(union.min, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(union.max, [6.0, 7.0, 8.0])

    def test_intersection(self):
        """Test box intersection."""
        box1 = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        box2 = Box(np.array([3.0, 4.0, 5.0]), np.array([6.0, 7.0, 8.0]))

        intersection = box1.intersection(box2)
        np.testing.assert_array_equal(intersection.min, [3.0, 4.0, 5.0])
        np.testing.assert_array_equal(intersection.max, [4.0, 5.0, 6.0])

        # Test non-intersecting boxes
        box3 = Box(np.array([10.0, 20.0, 30.0]), np.array([40.0, 50.0, 60.0]))
        empty_intersection = box1.intersection(box3)
        self.assertFalse(empty_intersection.is_valid())

    def test_closest_point(self):
        """Test finding closest point on box."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))

        # Point inside box - should find closest face point
        closest = box.closest_point_to([2.0, 3.0, 4.0])
        # This point is closest to the x=1 face
        np.testing.assert_array_equal(closest, [1.0, 3.0, 4.0])

        # Point outside box - should clamp to box
        closest = box.closest_point_to([0.0, 7.0, 9.0])
        np.testing.assert_array_equal(closest, [1.0, 5.0, 6.0])

    def test_distance_to_point(self):
        """Test distance calculation to point."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))

        # Point inside box - distance should be 0
        self.assertEqual(box.distance_to_point([2.0, 3.0, 4.0]), 0.0)

        # Point outside box
        self.assertEqual(box.distance_to_point([0.0, 2.0, 3.0]), 1.0)  # 1 unit away in x
        self.assertEqual(
            box.distance_to_point([0.0, 0.0, 0.0]), np.sqrt(1**2 + 2**2 + 3**2)
        )  # diagonal distance

    def test_string_representation(self):
        """Test string representation of box."""
        box = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        self.assertTrue("Box(min=[1. 2. 3.]" in str(box))
        self.assertTrue("max=[4. 5. 6.]" in str(box))

        invalid_box = Box()
        self.assertEqual(str(invalid_box), "Box(invalid)")

    def test_equality(self):
        """Test box equality comparison."""
        box1 = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        box2 = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        box3 = Box(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 7.0]))

        self.assertEqual(box1, box2)
        self.assertNotEqual(box1, box3)
        self.assertNotEqual(box1, "not_a_box")

        # Two invalid boxes should be equal
        invalid1 = Box()
        invalid2 = Box()
        self.assertEqual(invalid1, invalid2)


if __name__ == "__main__":
    unittest.main()
