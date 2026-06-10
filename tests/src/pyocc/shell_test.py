"""
Tests for the shell.py module containing Shell implementation.
"""
import unittest
import numpy as np
from OCC.Core.TopoDS import TopoDS_Shell
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeBox
from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_SHELL

from pyocc.shell import Shell
from pyocc.face import Face
from pyocc.solid import Solid


class ShellTest(unittest.TestCase):
    """Test suite for the shell module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create a sphere to get a simple closed shell
        sphere = BRepPrimAPI_MakeSphere(10.0).Shape()
        explorer = TopExp_Explorer(sphere, TopAbs_SHELL)
        self.assertTrue(explorer.More())
        self.sphere_shell = Shell(explorer.Current())

        # Create a box to get a closed shell
        box = BRepPrimAPI_MakeBox(10, 20, 30).Shape()
        explorer = TopExp_Explorer(box, TopAbs_SHELL)
        self.assertTrue(explorer.More())
        self.box_shell = Shell(explorer.Current())

        # Create an open shell (a box with one face removed)
        builder = BRep_Builder()
        open_shell = TopoDS_Shell()
        builder.MakeShell(open_shell)

        # Add all faces except one
        faces = list(self.box_shell.faces())
        for face in faces[1:]:
            builder.Add(open_shell, face.topods_shape())

        self.open_shell = Shell(open_shell)

    def test_closed(self):
        """Test checking if a shell is closed."""
        # Sphere shell should be closed
        self.assertTrue(self.sphere_shell.is_closed())

        # Box shell should be closed
        self.assertTrue(self.box_shell.is_closed())

        # Open shell should not be closed
        self.assertFalse(self.open_shell.is_closed())

    def test_manifold(self):
        """Test checking if a shell is manifold."""
        # All our test shells should be manifold
        self.assertTrue(self.sphere_shell.is_manifold())
        self.assertTrue(self.box_shell.is_manifold())
        self.assertTrue(self.open_shell.is_manifold())

    def test_container_mixins(self):
        """Test face, edge and vertex container mixins."""
        # Box shell should have 6 faces, 12 edges, and 8 vertices
        self.assertEqual(self.box_shell.num_faces(), 6)
        self.assertEqual(self.box_shell.num_edges(), 12)
        self.assertEqual(self.box_shell.num_vertices(), 8)

        # Open shell should have 5 faces
        self.assertEqual(self.open_shell.num_faces(), 5)

        # All faces should be valid Face objects
        for face in self.box_shell.faces():
            self.assertIsInstance(face, Face)

    def test_closest_point(self):
        """Test closest point calculation."""
        # Point inside the sphere
        datum = [0, 0, 0]
        point, elem, dist = self.sphere_shell.find_closest_point_data(datum)

        # Should be on the sphere (radius = 10)
        self.assertAlmostEqual(np.linalg.norm(point), 10.0, places=4)
        self.assertIsInstance(elem, Face)  # The closest element should be a face
        self.assertAlmostEqual(dist, 10.0, places=4)  # Distance to center is radius

        # Point outside the box
        datum = [20, 0, 0]
        point, elem, dist = self.box_shell.find_closest_point_data(datum)

        # Should be on the box face
        self.assertAlmostEqual(point[0], 10.0, places=4)  # X coordinate should be 10
        self.assertIsInstance(elem, Face)  # The closest element should be a face
        self.assertAlmostEqual(dist, 10.0, places=4)  # Distance to outside point is 10

    def test_string_representation(self):
        """Test string representation of shell."""
        # Shell string representation
        box_str = str(self.box_shell)
        self.assertTrue("Shell(" in box_str)
        self.assertTrue("6 faces" in box_str)
        self.assertTrue("closed" in box_str)

        # Open shell string representation
        open_str = str(self.open_shell)
        self.assertTrue("Shell(" in open_str)
        self.assertTrue("5 faces" in open_str)
        self.assertTrue("open" in open_str)


if __name__ == '__main__':
    unittest.main()