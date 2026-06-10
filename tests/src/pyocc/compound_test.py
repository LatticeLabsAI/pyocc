"""
Tests for the compound.py module containing Compound implementation.
"""
import unittest
import os
import tempfile
import numpy as np
from OCC.Core.TopoDS import TopoDS_Compound
# Use just the import without the specific class since it appears to be missing in this version
from OCC.Core import BRepBuilderAPI

from pyocc.compound import Compound
from pyocc.solid import Solid
from pyocc.shell import Shell
from pyocc.face import Face
from pyocc.edge import Edge
from pyocc.vertex import Vertex
from pyocc.geometry.box import Box


class CompoundTest(unittest.TestCase):
    """Test suite for the compound module."""

    def setUp(self):
        """Create test shapes for use in tests."""
        # Create primitive solids
        self.box = Solid.make_box(10, 20, 30)
        self.sphere = Solid.make_sphere(10)

        # Create a compound of solids
        self.solid_compound = Compound.make_from_shapes([self.box, self.sphere])

        # Create a compound of faces
        box_faces = list(self.box.faces())
        self.face_compound = Compound.make_from_shapes(box_faces[:2])  # Use first 2 faces

        # Create a compound of edges
        box_edges = list(self.box.edges())
        self.edge_compound = Compound.make_from_shapes(box_edges[:3])  # Use first 3 edges

        # Create a mixed compound
        self.mixed_compound = Compound.make_from_shapes([self.box, box_faces[0]])

    def test_initialization(self):
        """Test initialization from TopoDS_Compound."""
        # Since BRepBuilderAPI_MakeCompound isn't available, we'll use our own make_from_shapes method
        # to get a compound we can extract the raw TopoDS_Compound from
        solid_compound = Compound.make_from_shapes([self.box, self.sphere])
        occ_compound = solid_compound.topods_compound()

        # Initialize with Compound using the raw TopoDS_Compound
        compound = Compound(occ_compound)
        self.assertIsInstance(compound, Compound)

        # Test type checking
        with self.assertRaises(TypeError):
            Compound(self.box.topods_shape())  # Should raise TypeError as it's not a compound

    def test_make_from_shapes(self):
        """Test creating compounds from lists of shapes."""
        # Create from a list of solids
        solids = [self.box, self.sphere]
        compound = Compound.make_from_shapes(solids)
        self.assertIsInstance(compound, Compound)
        self.assertEqual(compound.num_solids(), 2)

        # Create from a list of faces
        faces = list(self.box.faces())[:3]  # Take 3 faces from the box
        face_compound = Compound.make_from_shapes(faces)
        self.assertIsInstance(face_compound, Compound)
        self.assertEqual(face_compound.num_faces(), 3)

        # Create from a mixed list
        mixed = [self.box, faces[0]]
        mixed_compound = Compound.make_from_shapes(mixed)
        self.assertIsInstance(mixed_compound, Compound)
        self.assertEqual(mixed_compound.num_solids(), 1)
        # The compound should have at least the faces from the box
        # Note: Adding a face that's already part of the box might not duplicate it
        self.assertGreaterEqual(mixed_compound.num_faces(), self.box.num_faces())

    def test_has_methods(self):
        """Test has_solids, has_shells, has_faces, has_edges methods."""
        # Solid compound should have solids
        self.assertTrue(self.solid_compound.has_solids())

        # Face compound should have faces but no solids
        self.assertFalse(self.face_compound.has_solids())
        self.assertTrue(self.face_compound.has_faces())

        # Edge compound should have edges but no faces or solids
        self.assertFalse(self.edge_compound.has_solids())
        self.assertFalse(self.edge_compound.has_faces())
        self.assertTrue(self.edge_compound.has_edges())

    def test_is_homogeneous(self):
        """Test is_homogeneous method."""
        # Solid compound should be homogeneous if it only contains solids
        self.assertTrue(self.solid_compound.is_homogeneous())

        # Face compound should be homogeneous if it only contains faces
        self.assertTrue(self.face_compound.is_homogeneous())

        # Edge compound should be homogeneous if it only contains edges
        self.assertTrue(self.edge_compound.is_homogeneous())

        # Mixed compound should not be homogeneous
        self.assertFalse(self.mixed_compound.is_homogeneous())

    def test_container_mixins(self):
        """Test container mixins."""
        # Test solid container mixin
        solids = list(self.solid_compound.solids())
        self.assertEqual(len(solids), 2)
        for solid in solids:
            self.assertIsInstance(solid, Solid)

        # Test face container mixin
        faces = list(self.face_compound.faces())
        self.assertEqual(len(faces), 2)
        for face in faces:
            self.assertIsInstance(face, Face)

        # Test edge container mixin
        edges = list(self.edge_compound.edges())
        self.assertEqual(len(edges), 3)
        for edge in edges:
            self.assertIsInstance(edge, Edge)

    def test_bounding_box(self):
        """Test bounding box calculation."""
        box = self.solid_compound.bounding_box()
        self.assertIsInstance(box, Box)

        # Bounding box should encompass both the box and sphere
        # Since sphere is at origin with radius 10, and box is at origin with size 10x20x30
        # The max dimensions should be the maximum of each shape's bounds
        # Box: [0,10] × [0,20] × [0,30]
        # Sphere: [-10,10] × [-10,10] × [-10,10]
        # So the bounding box should be [-10,10] × [-10,20] × [-10,30]
        self.assertAlmostEqual(box.min_x(), -10.0, places=4)
        self.assertAlmostEqual(box.max_x(), 10.0, places=4)
        self.assertAlmostEqual(box.min_y(), -10.0, places=4)
        self.assertAlmostEqual(box.max_y(), 20.0, places=4)
        self.assertAlmostEqual(box.min_z(), -10.0, places=4)
        self.assertAlmostEqual(box.max_z(), 30.0, places=4)

    def test_volume_properties(self):
        """Test volume calculation."""
        # Volume of the compound should be sum of the individual volumes
        expected_volume = self.box.volume() + self.sphere.volume()
        compound_volume = self.solid_compound.volume()
        self.assertAlmostEqual(compound_volume, expected_volume, places=1)

    def test_surface_properties(self):
        """Test surface area calculation."""
        # Surface area of a compound of faces should be sum of the face areas
        faces = list(self.face_compound.faces())
        expected_area = sum(face.area() for face in faces)
        compound_area = self.face_compound.area()
        self.assertAlmostEqual(compound_area, expected_area, places=4)

    def test_file_io(self):
        """Test file loading and saving methods."""
        # Test saving and loading STEP files
        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Save the solid compound to a STEP file
            self.solid_compound.save_to_step(tmp_path)

            # Load it back
            loaded_compound = Compound.load_from_step(tmp_path)

            # Check that it's a valid compound
            self.assertIsInstance(loaded_compound, Compound)
            self.assertTrue(loaded_compound.has_solids())

            # Basic sanity check: should have at least one solid
            self.assertGreaterEqual(loaded_compound.num_solids(), 1)
        finally:
            # Clean up
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_string_representation(self):
        """Test string representation of compound."""
        # Solid compound string representation
        solid_compound_str = str(self.solid_compound)
        self.assertTrue("Compound(" in solid_compound_str)
        self.assertTrue("2 solids" in solid_compound_str)

        # Face compound string representation
        face_compound_str = str(self.face_compound)
        self.assertTrue("Compound(" in face_compound_str)
        self.assertTrue("2 faces" in face_compound_str)

        # Edge compound string representation
        edge_compound_str = str(self.edge_compound)
        self.assertTrue("Compound(" in edge_compound_str)
        self.assertTrue("3 edges" in edge_compound_str)


if __name__ == '__main__':
    unittest.main()