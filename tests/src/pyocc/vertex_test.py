"""
Tests for the vertex.py module containing Vertex implementation.
"""
import unittest
import numpy as np
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.gp import gp_Pnt

from pyocc.vertex import Vertex
from pyocc.solid import Solid


class VertexTest(unittest.TestCase):
    """Test suite for the vertex module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create a point at origin
        self.origin_pnt = gp_Pnt(0, 0, 0)
        self.origin_vertex = Vertex(BRepBuilderAPI_MakeVertex(self.origin_pnt).Vertex())

        # Create another point
        self.other_pnt = gp_Pnt(10, 20, 30)
        self.other_vertex = Vertex(BRepBuilderAPI_MakeVertex(self.other_pnt).Vertex())

        # Create a box to get vertices from
        self.box = Solid.make_box(10, 20, 30)

    def test_point(self):
        """Test getting point coordinates from vertex."""
        # Check origin vertex
        pt = self.origin_vertex.point()
        self.assertIsInstance(pt, np.ndarray)
        self.assertEqual(pt.shape, (3,))
        np.testing.assert_array_equal(pt, [0, 0, 0])

        # Check other vertex
        pt = self.other_vertex.point()
        np.testing.assert_array_equal(pt, [10, 20, 30])

    def test_distance(self):
        """Test distance calculation between vertices."""
        # Distance between vertices
        dist = self.origin_vertex.distance(self.other_vertex)
        expected_dist = np.sqrt(10**2 + 20**2 + 30**2)
        self.assertAlmostEqual(dist, expected_dist, places=5)

        # Distance to self should be 0
        dist = self.origin_vertex.distance(self.origin_vertex)
        self.assertAlmostEqual(dist, 0.0, places=5)

        # Distance to shape
        dist = self.origin_vertex.distance(self.box)
        self.assertAlmostEqual(dist, 0.0, places=5)  # Origin is on the box

    def test_find_closest_point(self):
        """Test finding closest point on vertex."""
        # Point close to origin
        datum = [1, 1, 1]
        closest_point, param, distance = self.origin_vertex.find_closest_point_data(datum)

        np.testing.assert_array_equal(closest_point, [0, 0, 0])
        self.assertIsNone(param)  # No parameter for a vertex
        self.assertAlmostEqual(distance, np.sqrt(3), places=5)

    def test_string_representation(self):
        """Test string representation of vertex."""
        self.assertTrue("Vertex(0.000, 0.000, 0.000)" in str(self.origin_vertex))
        self.assertTrue("Vertex(10.000, 20.000, 30.000)" in str(self.other_vertex))


if __name__ == '__main__':
    unittest.main()
