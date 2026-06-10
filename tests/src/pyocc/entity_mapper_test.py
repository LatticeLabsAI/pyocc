"""
Test cases for the EntityMapper system.
"""

import unittest

import numpy as np

from pyocc.entity_mapper import EntityMapper
from pyocc.solid import Solid


class TestEntityMapper(unittest.TestCase):
    """Test cases for EntityMapper functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.box = Solid.make_box(2.0, 2.0, 2.0)
        self.sphere = Solid.make_sphere(1.0)
        self.mapper = EntityMapper()

    def test_entity_mapper_creation(self):
        """Test entity mapper creation."""
        self.assertIsNotNone(self.mapper)

    def test_shape_registration(self):
        """Test shape registration with mapper."""
        shape_id = self.mapper.register_shape(self.box)
        self.assertIsInstance(shape_id, int)
        self.assertGreaterEqual(shape_id, 0)

        # Test duplicate registration
        shape_id2 = self.mapper.register_shape(self.box)
        self.assertEqual(shape_id, shape_id2)  # Should return same ID

    def test_vertex_mapping(self):
        """Test vertex to array mapping."""
        shape_id = self.mapper.register_shape(self.box)

        # Get vertex array
        vertex_array = self.mapper.get_vertex_array(shape_id)
        self.assertIsInstance(vertex_array, np.ndarray)
        self.assertEqual(vertex_array.shape[1], 3)  # 3D coordinates
        self.assertEqual(vertex_array.shape[0], 8)  # Box has 8 vertices

    def test_edge_mapping(self):
        """Test edge to array mapping."""
        shape_id = self.mapper.register_shape(self.box)

        # Get edge connectivity array
        edge_array = self.mapper.get_edge_array(shape_id)
        self.assertIsInstance(edge_array, np.ndarray)
        self.assertEqual(edge_array.shape[1], 2)  # Each edge connects 2 vertices
        self.assertEqual(edge_array.shape[0], 12)  # Box has 12 edges

    def test_face_mapping(self):
        """Test face to array mapping."""
        shape_id = self.mapper.register_shape(self.box)

        # Get face array (triangulated)
        face_array = self.mapper.get_face_array(shape_id)
        self.assertIsInstance(face_array, np.ndarray)
        self.assertEqual(face_array.shape[1], 3)  # Triangular faces
        self.assertGreater(face_array.shape[0], 0)  # Should have triangles

    def test_vertex_lookup(self):
        """Test vertex entity lookup."""
        shape_id = self.mapper.register_shape(self.box)
        vertices = list(self.box.vertices())

        if vertices:
            vertex = vertices[0]
            vertex_id = self.mapper.get_vertex_id(shape_id, vertex)
            self.assertIsInstance(vertex_id, int)
            self.assertGreaterEqual(vertex_id, 0)

            # Test reverse lookup
            retrieved_vertex = self.mapper.get_vertex_by_id(shape_id, vertex_id)
            self.assertIsNotNone(retrieved_vertex)

    def test_edge_lookup(self):
        """Test edge entity lookup."""
        shape_id = self.mapper.register_shape(self.box)
        edges = list(self.box.edges())

        if edges:
            edge = edges[0]
            edge_id = self.mapper.get_edge_id(shape_id, edge)
            self.assertIsInstance(edge_id, int)
            self.assertGreaterEqual(edge_id, 0)

            # Test reverse lookup
            retrieved_edge = self.mapper.get_edge_by_id(shape_id, edge_id)
            self.assertIsNotNone(retrieved_edge)

    def test_face_lookup(self):
        """Test face entity lookup."""
        shape_id = self.mapper.register_shape(self.box)
        faces = list(self.box.faces())

        if faces:
            face = faces[0]
            face_id = self.mapper.get_face_id(shape_id, face)
            self.assertIsInstance(face_id, int)
            self.assertGreaterEqual(face_id, 0)

            # Test reverse lookup
            retrieved_face = self.mapper.get_face_by_id(shape_id, face_id)
            self.assertIsNotNone(retrieved_face)

    def test_multiple_shapes(self):
        """Test mapping multiple shapes."""
        box_id = self.mapper.register_shape(self.box)
        sphere_id = self.mapper.register_shape(self.sphere)

        self.assertNotEqual(box_id, sphere_id)

        # Test that arrays are different
        box_vertices = self.mapper.get_vertex_array(box_id)
        sphere_vertices = self.mapper.get_vertex_array(sphere_id)

        self.assertNotEqual(box_vertices.shape[0], sphere_vertices.shape[0])

    def test_array_updates(self):
        """Test array updates when shapes change."""
        shape_id = self.mapper.register_shape(self.box)

        # Get initial arrays
        initial_vertices = self.mapper.get_vertex_array(shape_id)
        initial_count = initial_vertices.shape[0]

        # Update shape (if mapper supports this)
        try:
            # Create a modified shape
            translated_box = self.box.translate(np.array([1.0, 0.0, 0.0]))
            new_shape_id = self.mapper.register_shape(translated_box)

            # Should get different ID for different shape
            if new_shape_id != shape_id:
                new_vertices = self.mapper.get_vertex_array(new_shape_id)
                self.assertEqual(new_vertices.shape[0], initial_count)  # Same topology

        except NotImplementedError:
            # Skip if update not implemented
            pass

    def test_entity_properties(self):
        """Test entity property storage and retrieval."""
        shape_id = self.mapper.register_shape(self.box)
        vertices = list(self.box.vertices())

        if vertices:
            vertex = vertices[0]
            vertex_id = self.mapper.get_vertex_id(shape_id, vertex)

            # Test setting properties
            self.mapper.set_vertex_property(shape_id, vertex_id, "color", "red")
            self.mapper.set_vertex_property(shape_id, vertex_id, "temperature", 25.0)

            # Test getting properties
            color = self.mapper.get_vertex_property(shape_id, vertex_id, "color")
            temperature = self.mapper.get_vertex_property(shape_id, vertex_id, "temperature")

            self.assertEqual(color, "red")
            self.assertEqual(temperature, 25.0)

    def test_connectivity_queries(self):
        """Test connectivity query methods."""
        shape_id = self.mapper.register_shape(self.box)

        # Test vertex-to-edge connectivity
        vertex_edges = self.mapper.get_vertex_edges(shape_id, 0)  # First vertex
        self.assertIsInstance(vertex_edges, list)
        self.assertGreater(len(vertex_edges), 0)

        # Test edge-to-face connectivity
        edge_faces = self.mapper.get_edge_faces(shape_id, 0)  # First edge
        self.assertIsInstance(edge_faces, list)
        self.assertGreater(len(edge_faces), 0)

    def test_geometric_data_access(self):
        """Test access to geometric data through mapper."""
        shape_id = self.mapper.register_shape(self.box)

        # Test vertex positions
        vertex_positions = self.mapper.get_vertex_positions(shape_id)
        self.assertIsInstance(vertex_positions, np.ndarray)
        self.assertEqual(vertex_positions.shape[1], 3)

        # Test edge vectors
        edge_vectors = self.mapper.get_edge_vectors(shape_id)
        self.assertIsInstance(edge_vectors, np.ndarray)
        self.assertEqual(edge_vectors.shape[1], 3)

        # Test face normals
        face_normals = self.mapper.get_face_normals(shape_id)
        self.assertIsInstance(face_normals, np.ndarray)
        self.assertEqual(face_normals.shape[1], 3)

    def test_batch_operations(self):
        """Test batch operations on multiple entities."""
        shape_id = self.mapper.register_shape(self.box)

        # Test batch property setting
        vertex_ids = list(range(8))  # All vertices
        colors = ["red", "green", "blue", "yellow", "cyan", "magenta", "black", "white"]

        self.mapper.set_vertex_properties_batch(shape_id, vertex_ids, "color", colors)

        # Test batch property retrieval
        retrieved_colors = self.mapper.get_vertex_properties_batch(shape_id, vertex_ids, "color")
        self.assertEqual(retrieved_colors, colors)

    def test_memory_management(self):
        """Test memory management and cleanup."""
        # Register multiple shapes
        shape_ids = []
        for i in range(10):
            box = Solid.make_box(1.0, 1.0, 1.0).translate(np.array([i, 0.0, 0.0]))
            shape_id = self.mapper.register_shape(box)
            shape_ids.append(shape_id)

        # Test cleanup
        for shape_id in shape_ids[:5]:
            self.mapper.unregister_shape(shape_id)

        # Test that unregistered shapes are no longer accessible
        try:
            self.mapper.get_vertex_array(shape_ids[0])
            self.fail("Should have raised exception for unregistered shape")
        except (KeyError, ValueError):
            pass  # Expected behavior

    def test_serialization(self):
        """Test mapper serialization and deserialization."""
        shape_id = self.mapper.register_shape(self.box)

        # Set some properties
        self.mapper.set_vertex_property(shape_id, 0, "color", "red")

        # Test export to dictionary
        data = self.mapper.to_dict()
        self.assertIsInstance(data, dict)

        # Test import from dictionary
        new_mapper = EntityMapper()
        new_mapper.from_dict(data)

        # Verify data was preserved
        color = new_mapper.get_vertex_property(shape_id, 0, "color")
        self.assertEqual(color, "red")


if __name__ == "__main__":
    unittest.main()
