
"""
Test suite for the Interval class.
"""
import unittest
import math
from pyocc.geometry.interval import Interval


class IntervalTest(unittest.TestCase):
    """Test suite for the Interval class."""

    def test_constructor(self):
        """Test the constructor properly orders endpoints."""
        interval1 = Interval(1.0, 5.0)
        self.assertEqual(interval1.a, 1.0)
        self.assertEqual(interval1.b, 5.0)

        # Test auto-reordering of reversed inputs
        interval2 = Interval(5.0, 1.0)
        self.assertEqual(interval2.a, 1.0)
        self.assertEqual(interval2.b, 5.0)

    def test_invalid(self):
        """Test the creation and detection of invalid intervals."""
        invalid_interval = Interval.invalid()
        self.assertFalse(invalid_interval.is_valid())

        valid_interval = Interval(1.0, 2.0)
        self.assertTrue(valid_interval.is_valid())

    def test_properties(self):
        """Test basic interval properties."""
        interval = Interval(2.0, 6.0)
        self.assertEqual(interval.length(), 4.0)
        self.assertEqual(interval.middle(), 4.0)

    def test_interpolate(self):
        """Test linear interpolation within the interval."""
        interval = Interval(1.0, 5.0)
        self.assertEqual(interval.interpolate(0.0), 1.0)
        self.assertEqual(interval.interpolate(1.0), 5.0)
        self.assertEqual(interval.interpolate(0.5), 3.0)

    def test_offset(self):
        """Test interval offsetting."""
        interval = Interval(1.0, 5.0)
        offset_interval = interval.offset(2.0)
        self.assertEqual(offset_interval.a, -1.0)
        self.assertEqual(offset_interval.b, 7.0)

        shrink_interval = interval.offset(-0.5)
        self.assertEqual(shrink_interval.a, 1.5)
        self.assertEqual(shrink_interval.b, 4.5)

    def test_contains_value(self):
        """Test if the interval contains a value."""
        interval = Interval(1.0, 5.0)
        self.assertTrue(interval.contains_value(3.0))
        self.assertTrue(interval.contains_value(1.0))
        self.assertTrue(interval.contains_value(5.0))
        self.assertFalse(interval.contains_value(0.9))
        self.assertFalse(interval.contains_value(5.1))

        # Test tolerance
        self.assertTrue(interval.contains_value(0.99, tol=0.02))
        self.assertTrue(interval.contains_value(5.01, tol=0.02))

    def test_contains_interval(self):
        """Test if the interval contains another interval."""
        interval = Interval(1.0, 5.0)
        self.assertTrue(interval.contains_interval(Interval(2.0, 4.0)))
        self.assertTrue(interval.contains_interval(Interval(1.0, 5.0)))
        self.assertFalse(interval.contains_interval(Interval(0.9, 4.0)))
        self.assertFalse(interval.contains_interval(Interval(2.0, 5.1)))

    def test_encompass(self):
        """Test expanding an interval to encompass values and intervals."""
        interval = Interval(2.0, 4.0)

        # Encompass a value
        interval.encompass_value(5.0)
        self.assertEqual(interval.a, 2.0)
        self.assertEqual(interval.b, 5.0)

        interval.encompass_value(1.0)
        self.assertEqual(interval.a, 1.0)
        self.assertEqual(interval.b, 5.0)

        # Encompass an interval
        interval.encompass_interval(Interval(0.0, 6.0))
        self.assertEqual(interval.a, 0.0)
        self.assertEqual(interval.b, 6.0)

        # Encompass an invalid interval should not change it
        invalid_interval = Interval.invalid()
        interval.encompass_interval(invalid_interval)
        self.assertEqual(interval.a, 0.0)
        self.assertEqual(interval.b, 6.0)

    def test_equals(self):
        """Test equality comparison between intervals."""
        interval1 = Interval(1.0, 5.0)
        interval2 = Interval(1.0, 5.0)
        interval3 = Interval(1.0, 6.0)
        self.assertEqual(interval1, interval2)
        self.assertNotEqual(interval1, interval3)
        self.assertNotEqual(interval1, "not_an_interval")


if __name__ == '__main__':
    unittest.main()
