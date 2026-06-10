"""
Test cases for the Shape base class.
"""

import unittest

import numpy as np

from pyocc.edge import Edge
from pyocc.face import Face
from pyocc.shape import Shape
from pyocc.solid import Solid
from pyocc.vertex import Vertex


class TestShape(unittest.TestCase):
    """Test cases for Shape class functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.box = Solid.make_box(1.0, 2.0, 3.0)
        self.sphere = Solid.make_sphere(1.0)

    def test_shape_creation(self):
        """Test basic shape creation and properties."""
        self.assertIsInstance(self.box, Shape)
        self.assertIsInstance(self.sphere, Shape)
        self.assertIsNotNone(self.box.topods_shape())
        self.assertIsNotNone(self.sphere.topods_shape())

    def test_shape_validity(self):
        """Test shape validity checking."""
        self.assertTrue(self.box.valid())
        self.assertTrue(self.sphere.valid())

    def test_shape_hash_and_equality(self):
        """Test shape hashing and equality."""
        box1 = Solid.make_box(1.0, 2.0, 3.0)
        Solid.make_box(1.0, 2.0, 3.0)

        # Different objects should have different hashes
        # (unless they're the exact same TopoDS_Shape)
        self.assertIsInstance(hash(self.box), int)
        self.assertIsInstance(hash(box1), int)

    def test_bounding_box(self):
        """Test bounding box calculation."""
        from pyocc.geometry.box import Box

        bbox = self.box.box()
        self.assertIsInstance(bbox, Box)

        # Check box dimensions
        dimensions = bbox.size()
        np.testing.assert_array_almost_equal(dimensions, [1.0, 2.0, 3.0])

    def test_exact_bounding_box(self):
        """Test exact bounding box calculation."""
        from pyocc.geometry.box import Box

        bbox = self.box.exact_box()
        self.assertIsInstance(bbox, Box)

    def test_transformations(self):
        """Test shape transformations."""
        # Translation
        offset = np.array([1.0, 2.0, 3.0])
        translated = self.box.translate(offset)
        self.assertIsInstance(translated, Shape)

        # Rotation
        axis = np.array([0.0, 0.0, 1.0])
        angle = np.pi / 4
        origin = np.array([0.0, 0.0, 0.0])
        rotated = self.box.rotate_axis_angle(axis, angle, origin)
        self.assertIsInstance(rotated, Shape)

        # Scaling
        scale_vector = np.array([2.0, 2.0, 2.0])
        scaled = self.box.scale(scale_vector)
        self.assertIsInstance(scaled, Shape)

    def test_scale_to_unit_box(self):
        """Test scaling to unit box."""
        scaled = self.box.scale_to_unit_box()
        self.assertIsInstance(scaled, Shape)

        # Check that it fits in [-1, 1]³
        bbox = scaled.exact_box()
        self.assertTrue(np.all(bbox.min >= -1.0))
        self.assertTrue(np.all(bbox.max <= 1.0))

    def test_closest_point_data(self):
        """Test closest point finding."""
        # Test point inside the box
        point = np.array([0.5, 1.0, 1.5])
        closest_data = self.box.find_closest_point_data(point)

        self.assertIsInstance(closest_data, tuple)
        self.assertEqual(len(closest_data), 3)
        closest_point, face, distance = closest_data
        self.assertIsInstance(closest_point, np.ndarray)
        self.assertIsInstance(face, Face)
        self.assertIsInstance(distance, float)

    def test_container_mixins(self):
        """Test vertex, edge, and face container functionality."""
        # Test vertex container
        num_vertices = self.box.num_vertices()
        self.assertIsInstance(num_vertices, int)
        self.assertGreater(num_vertices, 0)

        vertices = list(self.box.vertices())
        self.assertEqual(len(vertices), num_vertices)
        for vertex in vertices:
            self.assertIsInstance(vertex, Vertex)

        # Test edge container
        num_edges = self.box.num_edges()
        self.assertIsInstance(num_edges, int)
        self.assertGreater(num_edges, 0)

        edges = list(self.box.edges())
        self.assertEqual(len(edges), num_edges)
        for edge in edges:
            self.assertIsInstance(edge, Edge)

        # Test face container
        num_faces = self.box.num_faces()
        self.assertIsInstance(num_faces, int)
        self.assertEqual(num_faces, 6)  # Box should have 6 faces

        faces = list(self.box.faces())
        self.assertEqual(len(faces), num_faces)
        for face in faces:
            self.assertIsInstance(face, Face)

    def test_surface_properties(self):
        """Test surface property calculations."""
        area = self.box.area()
        self.assertIsInstance(area, float)
        self.assertGreater(area, 0)

        # Box with dimensions 1x2x3 should have surface area 2*(1*2 + 1*3 + 2*3) = 22
        expected_area = 2 * (1 * 2 + 1 * 3 + 2 * 3)
        self.assertAlmostEqual(area, expected_area, places=5)

    def test_volume_properties(self):
        """Test volume property calculations."""
        volume = self.box.volume()
        self.assertIsInstance(volume, float)
        self.assertGreater(volume, 0)

        # Box with dimensions 1x2x3 should have volume 6
        self.assertAlmostEqual(volume, 6.0, places=5)

        # Test center of mass
        center = self.box.center_of_mass()
        self.assertIsInstance(center, np.ndarray)
        self.assertEqual(center.shape, (3,))

    def test_triangulation(self):
        """Test triangulation functionality."""
        self.box.triangulate_all_faces()
        triangles = self.box.get_triangles()

        self.assertIsInstance(triangles, tuple)
        self.assertEqual(len(triangles), 2)

        vertices, triangle_indices = triangles

        self.assertIsInstance(vertices, np.ndarray)
        self.assertIsInstance(triangle_indices, np.ndarray)
        self.assertEqual(vertices.shape[1], 3)  # 3D vertices
        self.assertEqual(triangle_indices.shape[1], 3)  # Triangle indices

    def test_topological_queries(self):
        """Test topological query methods."""
        # Get an edge from the box
        edges = list(self.box.edges())
        if edges:
            edge = edges[0]

            # Test vertices from edge
            edge_vertices = self.box.vertices_from_edge(edge)
            self.assertEqual(len(edge_vertices), 2)
            for vertex in edge_vertices:
                self.assertIsInstance(vertex, Vertex)

    def test_file_io(self):
        """Test file I/O operations."""
        import os
        import tempfile

        # Test native OCC format
        with tempfile.NamedTemporaryFile(suffix=".brep", delete=False) as f:
            temp_file = f.name

        try:
            # Save to file
            self.box.save_to_occ_native(temp_file)
            self.assertTrue(os.path.exists(temp_file))
            self.assertGreater(os.path.getsize(temp_file), 0)
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)


if __name__ == "__main__":
    unittest.main()
