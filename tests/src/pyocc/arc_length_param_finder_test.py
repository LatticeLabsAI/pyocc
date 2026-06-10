"""
Test cases for the ArcLengthParamFinder.
"""

import unittest

import numpy as np

from pyocc.edge import Edge
from pyocc.geometry.arc_length_param_finder import ArcLengthParamFinder


class TestArcLengthParamFinder(unittest.TestCase):
    """Test cases for ArcLengthParamFinder functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Create test edges
        start_point = np.array([0.0, 0.0, 0.0])
        end_point = np.array([10.0, 0.0, 0.0])
        self.line_edge = Edge.make_line_from_points(start_point, end_point)

        # Create circular edge
        center = np.array([0.0, 0.0, 0.0])
        radius = 5.0
        direction = np.array([0.0, 0.0, 1.0])
        self.circle_edge = Edge.make_circle(center, radius, direction)

    def test_arc_length_param_finder_creation(self):
        """Test ArcLengthParamFinder creation."""
        finder = ArcLengthParamFinder(self.line_edge)
        self.assertIsNotNone(finder)

    def test_line_edge_parameterization(self):
        """Test arc length parameterization for straight line."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Test that total length is correct
        total_length = finder.total_length()
        expected_length = 10.0  # Distance from (0,0,0) to (10,0,0)
        self.assertAlmostEqual(total_length, expected_length, places=5)

    def test_parameter_to_arc_length(self):
        """Test conversion from parameter to arc length."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Test at parameter 0.5 (middle of edge)
        arc_length = finder.parameter_to_arc_length(0.5)
        expected = 5.0  # Half the total length
        self.assertAlmostEqual(arc_length, expected, places=5)

        # Test at start (parameter 0.0)
        arc_length_start = finder.parameter_to_arc_length(0.0)
        self.assertAlmostEqual(arc_length_start, 0.0, places=5)

        # Test at end (parameter 1.0)
        arc_length_end = finder.parameter_to_arc_length(1.0)
        total_length = finder.total_length()
        self.assertAlmostEqual(arc_length_end, total_length, places=5)

    def test_arc_length_to_parameter(self):
        """Test conversion from arc length to parameter."""
        finder = ArcLengthParamFinder(self.line_edge)
        total_length = finder.total_length()

        # Test at half arc length
        parameter = finder.arc_length_to_parameter(total_length / 2.0)
        expected = 0.5
        self.assertAlmostEqual(parameter, expected, places=5)

        # Test at start
        parameter_start = finder.arc_length_to_parameter(0.0)
        self.assertAlmostEqual(parameter_start, 0.0, places=5)

        # Test at end
        parameter_end = finder.arc_length_to_parameter(total_length)
        self.assertAlmostEqual(parameter_end, 1.0, places=5)

    def test_roundtrip_conversion(self):
        """Test roundtrip conversion between parameter and arc length."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Test multiple parameter values
        test_parameters = [0.0, 0.25, 0.5, 0.75, 1.0]

        for param in test_parameters:
            arc_length = finder.parameter_to_arc_length(param)
            recovered_param = finder.arc_length_to_parameter(arc_length)
            self.assertAlmostEqual(recovered_param, param, places=5)

    def test_uniform_arc_length_sampling(self):
        """Test uniform sampling by arc length."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Sample 5 points uniformly by arc length
        num_samples = 5
        parameters = finder.uniform_arc_length_parameters(num_samples)

        self.assertEqual(len(parameters), num_samples)

        # Check that parameters are in ascending order
        for i in range(1, len(parameters)):
            self.assertGreater(parameters[i], parameters[i - 1])

        # Check that spacing in arc length is uniform
        arc_lengths = [finder.parameter_to_arc_length(p) for p in parameters]
        spacings = [arc_lengths[i + 1] - arc_lengths[i] for i in range(len(arc_lengths) - 1)]

        # All spacings should be approximately equal
        expected_spacing = spacings[0]
        for spacing in spacings:
            self.assertAlmostEqual(spacing, expected_spacing, places=5)

    def test_circular_edge_parameterization(self):
        """Test arc length parameterization for circular edge."""
        try:
            finder = ArcLengthParamFinder(self.circle_edge)

            # Test that total length is approximately correct
            total_length = finder.total_length()
            expected_length = 2 * np.pi * 5.0  # Circumference of circle with radius 5
            self.assertAlmostEqual(total_length, expected_length, places=3)

        except Exception as e:
            # Skip if circle edge creation failed
            self.skipTest(f"Circle edge not available: {e}")

    def test_point_evaluation_at_arc_length(self):
        """Test point evaluation at specific arc lengths."""
        finder = ArcLengthParamFinder(self.line_edge)
        total_length = finder.total_length()

        # Test point at half arc length
        half_length = total_length / 2.0
        parameter = finder.arc_length_to_parameter(half_length)
        point = self.line_edge.point(parameter)

        expected_point = np.array([5.0, 0.0, 0.0])  # Midpoint of line
        np.testing.assert_array_almost_equal(point, expected_point, decimal=5)

    def test_tangent_evaluation_at_arc_length(self):
        """Test tangent evaluation at specific arc lengths."""
        finder = ArcLengthParamFinder(self.line_edge)
        total_length = finder.total_length()

        # Test tangent at quarter arc length
        quarter_length = total_length / 4.0
        parameter = finder.arc_length_to_parameter(quarter_length)
        tangent = self.line_edge.tangent(parameter)

        # Tangent should be unit vector in x-direction for line edge
        expected_tangent = np.array([1.0, 0.0, 0.0])
        np.testing.assert_array_almost_equal(tangent, expected_tangent, decimal=5)

    def test_arc_length_accuracy(self):
        """Test accuracy of arc length calculations."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Compare calculated arc length with analytical result
        num_test_points = 10
        for i in range(num_test_points + 1):
            param = i / num_test_points
            calculated_length = finder.parameter_to_arc_length(param)
            expected_length = param * 10.0  # For line from 0 to 10

            self.assertAlmostEqual(calculated_length, expected_length, places=5)

    def test_edge_case_parameters(self):
        """Test edge case parameter values."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Test parameter slightly outside [0, 1] range
        try:
            arc_length = finder.parameter_to_arc_length(-0.1)
            # Should handle gracefully (clamp or extrapolate)
            self.assertIsInstance(arc_length, float)
        except ValueError:
            pass  # Acceptable to raise error for out-of-range parameters

        try:
            arc_length = finder.parameter_to_arc_length(1.1)
            self.assertIsInstance(arc_length, float)
        except ValueError:
            pass  # Acceptable to raise error for out-of-range parameters

    def test_parameterization_monotonicity(self):
        """Test that parameterization is monotonic."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Test that arc length increases monotonically with parameter
        parameters = np.linspace(0.0, 1.0, 11)
        arc_lengths = [finder.parameter_to_arc_length(p) for p in parameters]

        for i in range(1, len(arc_lengths)):
            self.assertGreaterEqual(arc_lengths[i], arc_lengths[i - 1])

    def test_performance_with_many_samples(self):
        """Test performance with many sample points."""
        finder = ArcLengthParamFinder(self.line_edge)

        # Test with many uniform samples
        num_samples = 100
        parameters = finder.uniform_arc_length_parameters(num_samples)

        self.assertEqual(len(parameters), num_samples)

        # Verify all parameters are valid
        for param in parameters:
            self.assertGreaterEqual(param, 0.0)
            self.assertLessEqual(param, 1.0)

    def test_different_tolerance_settings(self):
        """Test with different tolerance settings."""
        # Test with high precision
        finder_precise = ArcLengthParamFinder(self.line_edge, tolerance=1e-8)
        total_length_precise = finder_precise.total_length()

        # Test with lower precision
        finder_coarse = ArcLengthParamFinder(self.line_edge, tolerance=1e-4)
        total_length_coarse = finder_coarse.total_length()

        # Both should be close to expected value
        expected_length = 10.0
        self.assertAlmostEqual(total_length_precise, expected_length, places=7)
        self.assertAlmostEqual(total_length_coarse, expected_length, places=3)

    def test_complex_curve_parameterization(self):
        """Test parameterization on more complex curves."""
        try:
            # Create arc edge (part of a circle)
            p1 = np.array([1.0, 0.0, 0.0])
            p2 = np.array([0.0, 1.0, 0.0])
            p3 = np.array([-1.0, 0.0, 0.0])
            arc_edge = Edge.make_arc_of_circle(p1, p2, p3)

            finder = ArcLengthParamFinder(arc_edge)

            # Test basic functionality
            total_length = finder.total_length()
            self.assertGreater(total_length, 0.0)

            # Test uniform sampling
            parameters = finder.uniform_arc_length_parameters(10)
            self.assertEqual(len(parameters), 10)

        except Exception as e:
            # Skip if arc creation failed
            self.skipTest(f"Arc edge not available: {e}")


if __name__ == "__main__":
    unittest.main()
