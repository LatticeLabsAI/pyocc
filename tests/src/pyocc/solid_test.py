"""
Tests for the solid.py module containing Solid implementation.
"""
import unittest
import numpy as np
from OCC.Core.TopoDS import TopoDS_Solid
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeCone
)
from OCC.Core.gp import gp_Pnt, gp_Dir, gp_Ax2

from pyocc.solid import Solid
from pyocc.shell import Shell
from pyocc.face import Face
from pyocc.edge import Edge
from pyocc.vertex import Vertex
from pyocc.geometry.box import Box


class SolidTest(unittest.TestCase):
    """Test suite for the solid module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create primitive solids
        self.box = Solid.make_box(10, 20, 30)
        self.sphere = Solid.make_sphere(10)
        self.cylinder = Solid.make_cylinder(5, 20)
        self.cone = Solid.make_cone(8, 2, 15)

    def test_primitive_creation(self):
        """Test creation of primitive solids."""
        # Check box dimensions
        bounds = self.box.bounding_box()
        self.assertIsInstance(bounds, Box)
        self.assertAlmostEqual(bounds.width(), 10, places=5)
        self.assertAlmostEqual(bounds.height(), 20, places=5)
        self.assertAlmostEqual(bounds.depth(), 30, places=5)

        # Check sphere radius
        sphere_vertex = next(self.sphere.vertices())
        center_to_vertex = np.linalg.norm(sphere_vertex.point())
        self.assertAlmostEqual(center_to_vertex, 10.0, places=4)

        # Check cylinder dimensions
        cylinder_bounds = self.cylinder.bounding_box()
        self.assertAlmostEqual(cylinder_bounds.width(), 10.0, places=4)  # 2*radius
        self.assertAlmostEqual(cylinder_bounds.height(), 10.0, places=4)  # 2*radius
        self.assertAlmostEqual(cylinder_bounds.depth(), 20.0, places=4)  # height

        # Check cone dimensions
        cone_bounds = self.cone.bounding_box()
        self.assertAlmostEqual(cone_bounds.width(), 16.0, places=4)  # 2*base_radius
        self.assertAlmostEqual(cone_bounds.height(), 16.0, places=4)  # 2*base_radius
        self.assertAlmostEqual(cone_bounds.depth(), 15.0, places=4)  # height

    def test_boolean_operations(self):
        """Test boolean operations."""
        # Create two overlapping boxes
        box1 = Solid.make_box(10, 10, 10)
        box2 = Solid.make_box(10, 10, 10, gp_Pnt(5, 5, 5))

        # Union
        union = Solid.union(box1, box2)
        self.assertIsInstance(union, Solid)
        union_volume = union.volume()
        # Volume should be greater than either box alone
        self.assertGreater(union_volume, box1.volume())
        self.assertGreater(union_volume, box2.volume())

        # Intersection
        intersection = Solid.intersection(box1, box2)
        self.assertIsInstance(intersection, Solid)
        intersection_volume = intersection.volume()
        # Volume should be less than either box
        self.assertLess(intersection_volume, box1.volume())
        self.assertLess(intersection_volume, box2.volume())
        self.assertGreater(intersection_volume, 0)

        # Subtraction
        subtraction = Solid.subtraction(box1, box2)
        self.assertIsInstance(subtraction, Solid)
        subtraction_volume = subtraction.volume()
        # Volume should be less than the first box
        self.assertLess(subtraction_volume, box1.volume())

    def test_volume_properties(self):
        """Test volume and center of mass calculations."""
        # Box volume = L * W * H
        box_volume = self.box.volume()
        self.assertAlmostEqual(box_volume, 10 * 20 * 30, places=1)

        # Box center of mass should be at the center
        box_com = self.box.center_of_mass()
        np.testing.assert_array_almost_equal(box_com, [5, 10, 15], decimal=4)

        # Sphere volume = (4/3) * π * r^3
        sphere_volume = self.sphere.volume()
        expected_sphere_volume = (4/3) * np.pi * 10**3
        self.assertAlmostEqual(sphere_volume, expected_sphere_volume, places=1)

        # Sphere center of mass should be at the center
        sphere_com = self.sphere.center_of_mass()
        np.testing.assert_array_almost_equal(sphere_com, [0, 0, 0], decimal=4)

    def test_container_mixins(self):
        """Test shell, face, edge and vertex container mixins."""
        # Box should have 1 shell, 6 faces, 12 edges, and 8 vertices
        self.assertEqual(self.box.num_shells(), 1)
        self.assertEqual(self.box.num_faces(), 6)
        self.assertEqual(self.box.num_edges(), 12)
        self.assertEqual(self.box.num_vertices(), 8)

        # All shells should be valid Shell objects
        for shell in self.box.shells():
            self.assertIsInstance(shell, Shell)

        # All faces should be valid Face objects
        for face in self.box.faces():
            self.assertIsInstance(face, Face)

        # All edges should be valid Edge objects
        for edge in self.box.edges():
            self.assertIsInstance(edge, Edge)

        # All vertices should be valid Vertex objects
        for vertex in self.box.vertices():
            self.assertIsInstance(vertex, Vertex)

    def test_topology_from_element(self):
        """Test getting topology from elements."""
        # Get a vertex from the box
        box_vertex = next(self.box.vertices())

        # Get edges from vertex
        edges = list(self.box.edges_from_vertex(box_vertex))
        self.assertEqual(len(edges), 3)  # Each vertex connects to 3 edges

        # Get a face from the box
        box_face = next(self.box.faces())

        # Get edges from face
        edges = list(self.box.edges_from_face(box_face))
        self.assertEqual(len(edges), 4)  # Each face has 4 edges

    def test_closest_point(self):
        """Test closest point calculation."""
        # Point outside the box
        datum = [20, 0, 0]
        point, elem, dist = self.box.find_closest_point_data(datum)

        # Should be on the box face
        self.assertAlmostEqual(point[0], 10.0, places=4)  # X coordinate should be 10
        self.assertIsInstance(elem, Face)  # The closest element should be a face
        self.assertAlmostEqual(dist, 10.0, places=4)  # Distance to outside point is 10

    def test_string_representation(self):
        """Test string representation of solid."""
        # Box string representation
        box_str = str(self.box)
        self.assertTrue("Solid(" in box_str)
        self.assertTrue("box" in box_str.lower())
        self.assertTrue("volume=" in box_str)

        # Sphere string representation
        sphere_str = str(self.sphere)
        self.assertTrue("Solid(" in sphere_str)
        self.assertTrue("sphere" in sphere_str.lower())
        self.assertTrue("volume=" in sphere_str)


if __name__ == '__main__':
    unittest.main()