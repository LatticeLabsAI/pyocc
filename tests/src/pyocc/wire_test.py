"""
Tests for the wire.py module containing Wire implementation.
"""
import unittest
import numpy as np
from OCC.Core.TopoDS import TopoDS_Wire
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeEdge
from OCC.Core.gp import gp_Pnt, gp_Circ, gp_XOY
from OCC.Core.GC import GC_MakeSegment

from pyocc.wire import Wire
from pyocc.edge import Edge
from pyocc.solid import Solid


class WireTest(unittest.TestCase):
    """Test suite for the wire module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create edges for an open wire (L shape)
        p1 = gp_Pnt(0, 0, 0)
        p2 = gp_Pnt(10, 0, 0)
        p3 = gp_Pnt(10, 10, 0)

        segment1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        segment2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()

        # Create the open wire
        open_wire_builder = BRepBuilderAPI_MakeWire()
        open_wire_builder.Add(segment1)
        open_wire_builder.Add(segment2)
        self.open_wire = Wire(open_wire_builder.Wire())

        # Create edges for a closed wire (triangle)
        p1 = gp_Pnt(0, 0, 0)
        p2 = gp_Pnt(10, 0, 0)
        p3 = gp_Pnt(5, 10, 0)

        segment1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        segment2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        segment3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p1).Value()).Edge()

        # Create the closed wire
        closed_wire_builder = BRepBuilderAPI_MakeWire()
        closed_wire_builder.Add(segment1)
        closed_wire_builder.Add(segment2)
        closed_wire_builder.Add(segment3)
        self.closed_wire = Wire(closed_wire_builder.Wire())

        # Create a box to get wires from
        self.box = Solid.make_box(10, 20, 30)

    def test_ordered_edges(self):
        """Test accessing ordered edges of a wire."""
        # Open wire should have 2 edges
        edges = self.open_wire.ordered_edges()
        self.assertEqual(len(edges), 2)
        self.assertTrue(all(isinstance(e, Edge) for e in edges))

        # Closed wire should have 3 edges
        edges = self.closed_wire.ordered_edges()
        self.assertEqual(len(edges), 3)
        self.assertTrue(all(isinstance(e, Edge) for e in edges))

    def test_closure(self):
        """Test checking if a wire is closed."""
        self.assertFalse(self.open_wire.is_closed())
        self.assertTrue(self.closed_wire.is_closed())

    def test_length(self):
        """Test length calculation."""
        # Open wire length: horizontal segment + vertical segment
        open_wire_length = self.open_wire.length()
        self.assertAlmostEqual(open_wire_length, 10.0 + 10.0, places=5)

        # Closed wire length: sum of the three sides of the triangle
        # Triangle vertices: (0,0,0), (10,0,0), (5,10,0)
        # Side 1: (0,0,0) to (10,0,0) = 10.0
        # Side 2: (10,0,0) to (5,10,0) = sqrt((10-5)² + (0-10)²) = sqrt(25+100) = sqrt(125)
        # Side 3: (5,10,0) to (0,0,0) = sqrt((5-0)² + (10-0)²) = sqrt(25+100) = sqrt(125)
        expected_closed_length = 10.0 + np.sqrt(125) + np.sqrt(125)
        closed_wire_length = self.closed_wire.length()
        self.assertAlmostEqual(closed_wire_length, expected_closed_length, places=5)

    def test_point_and_tangent(self):
        """Test point and tangent calculation."""
        # We'll test this using the closed wire which is more interesting
        # Get the midpoint of each segment
        params = [0.0, 1/3, 2/3]
        expected_points = [
            [0, 0, 0],  # Start point
            [10, 0, 0],  # Second vertex
            [5, 10, 0]   # Third vertex
        ]

        for i, param in enumerate(params):
            point = self.closed_wire.point(param)
            np.testing.assert_array_almost_equal(point, expected_points[i], decimal=5)

    def test_container_mixins(self):
        """Test vertex and edge container mixins."""
        # Closed wire (triangle) should have 3 edges and 3 vertices
        self.assertEqual(self.closed_wire.num_edges(), 3)
        self.assertEqual(self.closed_wire.num_vertices(), 3)

    def test_closest_point(self):
        """Test closest point calculation."""
        # Point near open wire
        datum = [5, -1, 0]
        point, param, dist = self.open_wire.find_closest_point_data(datum)

        np.testing.assert_array_almost_equal(point, [5, 0, 0], decimal=5)
        self.assertAlmostEqual(dist, 1.0, places=5)  # Distance is 1 unit in Y

        # Point inside the closed wire (triangle)
        datum = [5, 3, 0]
        point, param, dist = self.closed_wire.find_closest_point_data(datum)

        # This should find a point on one of the edges
        self.assertLess(dist, 10.0)  # Distance should be reasonable

    def test_string_representation(self):
        """Test string representation of wire."""
        # Open wire
        self.assertTrue("Wire(" in str(self.open_wire))
        self.assertTrue("2 edges" in str(self.open_wire))
        self.assertTrue("length=20.0" in str(self.open_wire))
        self.assertTrue("open" in str(self.open_wire))

        # Closed wire
        self.assertTrue("Wire(" in str(self.closed_wire))
        self.assertTrue("3 edges" in str(self.closed_wire))
        self.assertTrue("closed" in str(self.closed_wire))


if __name__ == '__main__':
    unittest.main()