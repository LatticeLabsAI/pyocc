"""
Tests for the face.py module containing Face implementation.
"""
import unittest
import numpy as np
from OCC.Core.TopoDS import TopoDS_Face
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.gp import gp_Pnt, gp_Dir, gp_Ax3, gp_Pln, gp_Circ, gp_XOY
from OCC.Core.GeomAbs import GeomAbs_Plane
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder

from pyocc.face import Face
from pyocc.wire import Wire
from pyocc.solid import Solid
from pyocc.geometry.box import Box
from pyocc.geometry.interval import Interval


class FaceTest(unittest.TestCase):
    """Test suite for the face module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create a planar face
        pln = gp_Pln(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
        self.plane_face = Face(BRepBuilderAPI_MakeFace(pln, -10, 10, -10, 10).Face())

        # Create a cylindrical face
        cylinder = BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape()
        # Get the cylindrical face from the cylinder shape
        cylinder_solid = Solid(cylinder)  # Convert to a Solid shape

        # Find and store the cylindrical face
        for face in cylinder_solid.faces():
            if face.surface_type() == "cylinder":
                self.cylinder_face = face
                break

        # Create a box to get faces from
        self.box = Solid.make_box(10, 20, 30)

    def test_surface_properties(self):
        """Test getting surface properties from face."""
        # Check if has surface
        self.assertTrue(self.plane_face.surface() is not None)
        self.assertTrue(self.cylinder_face.surface() is not None)

        # Check surface type
        self.assertEqual(self.plane_face.surface_type(), "plane")
        self.assertEqual(self.plane_face.surface_type_enum(), GeomAbs_Plane)

        # Check parameter bounds
        bounds = self.plane_face.uv_bounds()
        self.assertIsInstance(bounds, Box)
        self.assertEqual(bounds.width(), 20)  # -10 to 10
        self.assertEqual(bounds.height(), 20)  # -10 to 10

    def test_normal(self):
        """Test normal calculation."""
        # Normal at center of plane
        normal = self.plane_face.normal_at(0, 0)
        np.testing.assert_array_almost_equal(normal, [0, 0, 1], decimal=5)

        # Normal at edge of plane
        normal = self.plane_face.normal_at(10, 10)
        np.testing.assert_array_almost_equal(normal, [0, 0, 1], decimal=5)

        # Check normal vector sign is consistent with face orientation
        self.assertTrue(self.plane_face.consistent_normal_direction())

    def test_point_and_derivatives(self):
        """Test point and derivatives calculation."""
        # Point at center of plane
        pt = self.plane_face.point(0, 0)
        np.testing.assert_array_almost_equal(pt, [0, 0, 0], decimal=5)

        # Point at edge of plane
        pt = self.plane_face.point(10, 10)
        np.testing.assert_array_almost_equal(pt, [10, 10, 0], decimal=5)

        # First derivative in U direction
        du = self.plane_face.first_derivative_u(0, 0)
        np.testing.assert_array_almost_equal(du, [1, 0, 0], decimal=5)

        # First derivative in V direction
        dv = self.plane_face.first_derivative_v(0, 0)
        np.testing.assert_array_almost_equal(dv, [0, 1, 0], decimal=5)

    def test_curvature(self):
        """Test curvature calculation."""
        # Plane should have zero curvature
        curvature = self.plane_face.gaussian_curvature(0, 0)
        self.assertAlmostEqual(curvature, 0.0, places=5)

        mean_curvature = self.plane_face.mean_curvature(0, 0)
        self.assertAlmostEqual(mean_curvature, 0.0, places=5)

        # Cylinder should have non-zero curvature
        curvature = self.cylinder_face.gaussian_curvature(0, 5)  # Any point on the cylinder
        self.assertAlmostEqual(curvature, 0.0, places=5)  # Gaussian curvature is 0 for cylinder

        mean_curvature = self.cylinder_face.mean_curvature(0, 5)
        self.assertAlmostEqual(abs(mean_curvature), 1/(2*5.0), places=5)  # (1/radius + 0)/2 = 1/(2*radius)

    def test_project_point(self):
        """Test point projection."""
        # Point above the plane
        datum = [5, 5, 10]
        nearest_pt, uv, dist = self.plane_face.project_point(datum)

        np.testing.assert_array_almost_equal(nearest_pt, [5, 5, 0], decimal=5)
        self.assertIsInstance(uv, np.ndarray)
        self.assertEqual(uv.shape, (2,))
        self.assertAlmostEqual(dist, 10.0, places=5)

    def test_area(self):
        """Test area calculation."""
        # Plane face area
        area = self.plane_face.area()
        self.assertAlmostEqual(area, 400.0, places=1)  # 20x20

        # Box faces total area = 2(LW + LH + WH)
        box_faces_area = sum(face.area() for face in self.box.faces())
        expected_area = 2 * (10*20 + 10*30 + 20*30)
        self.assertAlmostEqual(box_faces_area, expected_area, places=1)

    def test_container_mixins(self):
        """Test wire, edge and vertex container mixins."""
        # Box face should have 1 wire, 4 edges, and 4 vertices
        box_face = next(self.box.faces())
        self.assertEqual(box_face.num_wires(), 1)
        self.assertEqual(box_face.num_edges(), 4)
        self.assertEqual(box_face.num_vertices(), 4)

    def test_closest_point(self):
        """Test closest point calculation."""
        # Point near plane
        datum = [5, 5, 2]
        point, uv, dist = self.plane_face.find_closest_point_data(datum)

        np.testing.assert_array_almost_equal(point, [5, 5, 0], decimal=5)
        self.assertIsInstance(uv, np.ndarray)
        self.assertEqual(uv.shape, (2,))
        self.assertAlmostEqual(dist, 2.0, places=5)  # Distance is 2 units in Z

    def test_string_representation(self):
        """Test string representation of face."""
        # Plane face
        self.assertTrue("Face(" in str(self.plane_face))
        self.assertTrue("plane" in str(self.plane_face).lower())
        self.assertTrue("area=" in str(self.plane_face))


if __name__ == '__main__':
    unittest.main()