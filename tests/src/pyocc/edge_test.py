"""
Tests for the edge.py module containing Edge implementation.
"""

import unittest

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.GC import GC_MakeSegment
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCC.Core.gp import gp, gp_Circ, gp_Pnt

from pyocc.edge import Edge
from pyocc.geometry.interval import Interval
from pyocc.solid import Solid


class EdgeTest(unittest.TestCase):
    """Test suite for the edge module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create a line segment
        p1 = gp_Pnt(0, 0, 0)
        p2 = gp_Pnt(10, 0, 0)
        segment = GC_MakeSegment(p1, p2).Value()
        self.line_edge = Edge(BRepBuilderAPI_MakeEdge(segment).Edge())

        # Create a circle
        circle = gp_Circ(gp.XOY(), 5.0)
        self.circle_edge = Edge(BRepBuilderAPI_MakeEdge(circle).Edge())

        # Create a box to get edges from
        self.box = Solid.make_box(10, 20, 30)

    def test_curve_properties(self):
        """Test getting curve properties from edge."""
        # Check if has curve
        self.assertTrue(self.line_edge.has_curve())
        self.assertTrue(self.circle_edge.has_curve())

        # Check curve type
        self.assertEqual(self.line_edge.curve_type(), "line")
        self.assertEqual(self.circle_edge.curve_type(), "circle")

        # Check curve type enum
        self.assertEqual(self.line_edge.curve_type_enum(), GeomAbs_Line)
        self.assertEqual(self.circle_edge.curve_type_enum(), GeomAbs_Circle)

        # Check parameter bounds
        bounds = self.line_edge.u_bounds()
        self.assertIsInstance(bounds, Interval)
        self.assertGreaterEqual(bounds.length(), 10.0)  # Length should be >= 10 (length of line)

        # Circle bounds should span full circle
        bounds = self.circle_edge.u_bounds()
        self.assertIsInstance(bounds, Interval)
        self.assertGreaterEqual(bounds.length(), 2 * np.pi)  # Length should be >= 2π

    def test_length(self):
        """Test length calculation."""
        # Line length
        line_length = self.line_edge.length()
        self.assertAlmostEqual(line_length, 10.0, places=5)

        # Circle length
        circle_length = self.circle_edge.length()
        self.assertAlmostEqual(circle_length, 2 * np.pi * 5.0, places=5)  # 2πr

    def test_point_and_tangent(self):
        """Test point and tangent calculation."""
        # Line points
        p0 = self.line_edge.point(0.0)
        p1 = self.line_edge.point(1.0)
        np.testing.assert_array_almost_equal(p0, [0, 0, 0], decimal=5)
        np.testing.assert_array_almost_equal(p1, [10, 0, 0], decimal=5)

        # Line tangent (should be constant)
        t0 = self.line_edge.tangent(0.0)
        t1 = self.line_edge.tangent(1.0)
        np.testing.assert_array_almost_equal(t0, [1, 0, 0], decimal=5)
        np.testing.assert_array_almost_equal(t1, [1, 0, 0], decimal=5)

        # First derivative
        d0 = self.line_edge.first_derivative(0.0)
        self.assertTrue(np.linalg.norm(d0) > 0)  # Non-zero derivative

    def test_point_raw_parameter(self):
        """Regression: point() with a raw curve parameter (outside the normalized 0..1 range).

        The raw-parameter branch previously read Interval.start/.end, which do not
        exist (Interval exposes .a/.b), raising an AttributeError that callers such
        as ugrid silently swallowed and replaced with default points. line_edge
        spans (0,0,0)->(10,0,0) with u_bounds == [0, 10], so raw parameters 5 and 10
        must evaluate to the real points on the curve.
        """
        np.testing.assert_array_almost_equal(self.line_edge.point(5.0), [5, 0, 0], decimal=5)
        np.testing.assert_array_almost_equal(self.line_edge.point(10.0), [10, 0, 0], decimal=5)

    def test_closed_and_periodic(self):
        """Test closed and periodic properties."""
        # Line segment is not closed or periodic
        self.assertFalse(self.line_edge.closed_curve())
        self.assertFalse(self.line_edge.periodic())

        # Circle is closed and periodic
        self.assertTrue(self.circle_edge.closed_curve())
        self.assertTrue(self.circle_edge.periodic())

        # Circle should also be a closed edge (forms a loop)
        self.assertTrue(self.circle_edge.closed_edge())

    def test_rational(self):
        """Test rational property."""
        # Lines are not rational
        self.assertFalse(self.line_edge.rational())

        # Circles are rational
        self.assertTrue(self.circle_edge.rational())

    def test_polyline(self):
        """Test polyline approximation."""
        # Get polyline from line segment
        points = self.line_edge.get_polyline(10)
        self.assertEqual(points.shape[1], 3)  # 3D points
        self.assertEqual(points.shape[0], 10)  # 10 points as requested

        # Check first and last points
        np.testing.assert_array_almost_equal(points[0], [0, 0, 0], decimal=5)
        np.testing.assert_array_almost_equal(points[-1], [10, 0, 0], decimal=5)

        # Get polyline from circle
        points = self.circle_edge.get_polyline(20)
        self.assertEqual(points.shape[1], 3)  # 3D points
        self.assertEqual(points.shape[0], 20)  # 20 points as requested

        # Check all points are on circle (radius = 5)
        for pt in points:
            radius = np.sqrt(pt[0] ** 2 + pt[1] ** 2)  # XY plane circle
            self.assertAlmostEqual(radius, 5.0, places=4)

    def test_closest_point(self):
        """Test closest point calculation."""
        # Point near line
        datum = [5, 1, 0]
        point, param, dist = self.line_edge.find_closest_point_data(datum)

        np.testing.assert_array_almost_equal(point, [5, 0, 0], decimal=5)
        self.assertAlmostEqual(param, 0.5, places=4)  # Should be midway
        self.assertAlmostEqual(dist, 1.0, places=5)  # Distance is 1 unit in Y

        # Point near circle
        datum = [0, 0, 0]  # Center of circle
        point, param, dist = self.circle_edge.find_closest_point_data(datum)

        # Should be on circle (radius = 5)
        self.assertAlmostEqual(np.linalg.norm(point), 5.0, places=4)
        self.assertAlmostEqual(dist, 5.0, places=4)  # Distance to center is radius

    def test_string_representation(self):
        """Test string representation of edge."""
        # Line edge
        self.assertTrue("Edge(line" in str(self.line_edge))
        self.assertTrue("length=10.0" in str(self.line_edge))
        self.assertTrue("open" in str(self.line_edge))

        # Circle edge
        self.assertTrue("Edge(circle" in str(self.circle_edge))
        self.assertTrue(f"length={(2*np.pi*5.0):.1f}" in str(self.circle_edge))
        self.assertTrue("closed" in str(self.circle_edge))


if __name__ == "__main__":
    unittest.main()
