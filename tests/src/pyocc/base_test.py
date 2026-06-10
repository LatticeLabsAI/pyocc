"""
Tests for the base.py module containing core mixin classes.
"""
import unittest
import numpy as np
from OCC.Core.TopoDS import TopoDS_Shape
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

# Import mixin classes for testing
from pyocc.base import (
    TopologyUtils,
    VertexContainerMixin,
    EdgeContainerMixin,
    FaceContainerMixin,
    WireContainerMixin,
    ShellContainerMixin,
    SolidContainerMixin,
    BottomUpFaceIterator,
    BottomUpEdgeIterator,
    SurfacePropertiesMixin,
    VolumePropertiesMixin,
    BoundingBoxMixin,
    TriangulatorMixin
)

# We need something that uses these mixins for testing
# Import Solid which uses several mixins
from pyocc.solid import Solid


class BaseTest(unittest.TestCase):
    """Test suite for the base module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create a simple box as our test solid
        occ_box = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
        self.box = Solid(occ_box)

    def test_topology_utils(self):
        """Test the TopologyUtils class."""
        # Test get_shapes_of_type
        from OCC.Core.TopAbs import TopAbs_FACE
        faces = TopologyUtils.get_shapes_of_type(self.box.topods_shape(), TopAbs_FACE)
        self.assertEqual(len(faces), 6)  # A box has 6 faces

    def test_vertex_container_mixin(self):
        """Test the VertexContainerMixin."""
        # A box has 8 vertices
        self.assertEqual(self.box.num_vertices(), 8)

        # Test iterator
        vertices = list(self.box.vertices())
        self.assertEqual(len(vertices), 8)

        # Check a vertex point is as expected
        # Note: this assumes the box is created with one corner at origin
        found_origin = False
        found_max_corner = False

        for v in vertices:
            pt = v.point()
            if np.allclose(pt, [0, 0, 0]):
                found_origin = True
            elif np.allclose(pt, [10, 20, 30]):
                found_max_corner = True

        self.assertTrue(found_origin)
        self.assertTrue(found_max_corner)

    def test_edge_container_mixin(self):
        """Test the EdgeContainerMixin."""
        # A box has 12 edges
        self.assertEqual(self.box.num_edges(), 12)

        # Test iterator
        edges = list(self.box.edges())
        self.assertEqual(len(edges), 12)

        # Test vertices_from_edge - each edge should have 2 vertices
        for edge in self.box.edges():
            vertices = self.box.vertices_from_edge(edge)
            self.assertEqual(len(vertices), 2)

    def test_face_container_mixin(self):
        """Test the FaceContainerMixin."""
        # A box has 6 faces
        self.assertEqual(self.box.num_faces(), 6)

        # Test iterator
        faces = list(self.box.faces())
        self.assertEqual(len(faces), 6)

        # Test vertices_from_face - each face should have 4 vertices for a box
        for face in self.box.faces():
            vertices = self.box.vertices_from_face(face)
            self.assertEqual(len(vertices), 4)

            # Also test edges_from_face - each face should have 4 edges for a box
            edges = self.box.edges_from_face(face)
            self.assertEqual(len(edges), 4)

            # And test wires_from_face - each face should have 1 outer wire
            wires = self.box.wires_from_face(face)
            self.assertEqual(len(wires), 1)

    def test_surface_properties_mixin(self):
        """Test the SurfacePropertiesMixin."""
        # Calculate the expected surface area of a 10x20x30 box
        expected_area = 2 * (10*20 + 10*30 + 20*30)  # 2*(front/back + top/bottom + left/right)

        # Test surface area calculation
        area = self.box.area()
        self.assertAlmostEqual(area, expected_area, delta=0.1)

    def test_volume_properties_mixin(self):
        """Test the VolumePropertiesMixin."""
        # Calculate the expected volume of a 10x20x30 box
        expected_volume = 10 * 20 * 30

        # Test volume calculation
        volume = self.box.volume()
        self.assertAlmostEqual(volume, expected_volume, delta=0.1)

        # Test center of mass - should be at (5, 10, 15) for a 10x20x30 box at origin
        com = self.box.center_of_mass()
        np.testing.assert_array_almost_equal(com, [5, 10, 15], decimal=1)

    def test_bounding_box_mixin(self):
        """Test the BoundingBoxMixin."""
        # Test fast bounding box
        box = self.box.box()
        np.testing.assert_array_almost_equal(box.min, [0, 0, 0], decimal=1)
        np.testing.assert_array_almost_equal(box.max, [10, 20, 30], decimal=1)

        # Test exact bounding box
        exact_box = self.box.exact_box()
        np.testing.assert_array_almost_equal(exact_box.min, [0, 0, 0], decimal=1)
        np.testing.assert_array_almost_equal(exact_box.max, [10, 20, 30], decimal=1)

        # Test scaling to a box
        scaled_box = self.box.scale_to_box(2.0)
        # The largest dimension (30) should become 2, so the scale is 1/15
        self.assertAlmostEqual(scaled_box.box().max[2], 2.0, delta=0.1)

        # Test scaling to unit box ([-1,1]³)
        unit_box = self.box.scale_to_unit_box()
        # The largest dimension (30) should become 2, so the max z should be 1.0
        self.assertAlmostEqual(unit_box.box().max[2], 1.0, delta=0.1)

    def test_triangulator_mixin(self):
        """Test the TriangulatorMixin."""
        # Triangulate the box
        self.box.triangulate_all_faces()

        # Get triangles
        vertices, triangles = self.box.get_triangles()

        # This is a placeholder test since the implementation is also a placeholder
        # In a real test, we'd check that we have the right number of triangles
        # and that the vertices are as expected

        # Get triangles with normals
        vertices, triangles, normals = self.box.get_triangles(return_normals=True)

        # The same placeholder caveat applies here


if __name__ == '__main__':
    unittest.main()
