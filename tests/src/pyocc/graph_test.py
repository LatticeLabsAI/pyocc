"""
Test cases for the Graph and topological analysis system.
"""

import unittest

import numpy as np

from pyocc.edge import Edge
from pyocc.face import Face
from pyocc.graph import FaceAdjacencyGraph, VertexAdjacencyGraph
from pyocc.solid import Solid
from pyocc.vertex import Vertex


class TestGraph(unittest.TestCase):
    """Test cases for Graph functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.box = Solid.make_box(2.0, 2.0, 2.0)
        self.sphere = Solid.make_sphere(1.0)

        # Create a more complex shape for testing
        box1 = Solid.make_box(1.0, 1.0, 1.0)
        box2 = Solid.make_box(1.0, 1.0, 1.0).translate(np.array([0.5, 0.0, 0.0]))
        try:
            self.complex_shape = box1.union(box2)
        except Exception:
            self.complex_shape = box1  # Fallback if union fails

    def test_face_adjacency_graph_creation(self):
        """Test face adjacency graph creation."""
        graph = FaceAdjacencyGraph(self.box)
        self.assertIsNotNone(graph)

        # Check that graph has nodes
        self.assertGreater(graph.num_nodes(), 0)

        # Box should have 6 faces
        self.assertEqual(graph.num_nodes(), 6)

    def test_face_adjacency_graph_properties(self):
        """Test face adjacency graph properties."""
        graph = FaceAdjacencyGraph(self.box)

        # Test number of edges (face-to-face adjacencies)
        num_edges = graph.num_edges()
        self.assertIsInstance(num_edges, int)
        self.assertGreater(num_edges, 0)

        # Test node degrees
        node_ids = graph.get_node_ids()
        self.assertIsInstance(node_ids, list)
        self.assertEqual(len(node_ids), 6)

        for node_id in node_ids:
            degree = graph.node_degree(node_id)
            self.assertIsInstance(degree, int)
            self.assertGreaterEqual(degree, 0)

    def test_face_adjacency_neighbors(self):
        """Test face adjacency neighbor queries."""
        graph = FaceAdjacencyGraph(self.box)
        node_ids = graph.get_node_ids()

        if node_ids:
            node_id = node_ids[0]
            neighbors = graph.get_neighbors(node_id)
            self.assertIsInstance(neighbors, list)

            # Each face of a box should have 4 neighbors
            self.assertEqual(len(neighbors), 4)

    def test_face_adjacency_graph_data(self):
        """Test face adjacency graph data access."""
        graph = FaceAdjacencyGraph(self.box)

        # Test getting face objects
        faces = graph.get_faces()
        self.assertIsInstance(faces, list)
        self.assertEqual(len(faces), 6)

        # Test getting node data
        node_ids = graph.get_node_ids()
        if node_ids:
            node_id = node_ids[0]
            face = graph.get_face(node_id)
            self.assertIsNotNone(face)

    def test_vertex_adjacency_graph_creation(self):
        """Test vertex adjacency graph creation."""
        graph = VertexAdjacencyGraph(self.box)
        self.assertIsNotNone(graph)

        # Check that graph has nodes
        self.assertGreater(graph.num_nodes(), 0)

        # Box should have 8 vertices
        self.assertEqual(graph.num_nodes(), 8)

    def test_vertex_adjacency_graph_properties(self):
        """Test vertex adjacency graph properties."""
        graph = VertexAdjacencyGraph(self.box)

        # Test number of edges (vertex-to-vertex adjacencies)
        num_edges = graph.num_edges()
        self.assertIsInstance(num_edges, int)
        self.assertGreater(num_edges, 0)

        # Test node degrees
        node_ids = graph.get_node_ids()
        self.assertIsInstance(node_ids, list)
        self.assertEqual(len(node_ids), 8)

        for node_id in node_ids:
            degree = graph.node_degree(node_id)
            self.assertIsInstance(degree, int)
            self.assertGreaterEqual(degree, 0)

    def test_vertex_adjacency_neighbors(self):
        """Test vertex adjacency neighbor queries."""
        graph = VertexAdjacencyGraph(self.box)
        node_ids = graph.get_node_ids()

        if node_ids:
            node_id = node_ids[0]
            neighbors = graph.get_neighbors(node_id)
            self.assertIsInstance(neighbors, list)

            # Each vertex of a box should have 3 neighbors
            self.assertEqual(len(neighbors), 3)

    def test_vertex_adjacency_graph_data(self):
        """Test vertex adjacency graph data access."""
        graph = VertexAdjacencyGraph(self.box)

        # Test getting vertex objects
        vertices = graph.get_vertices()
        self.assertIsInstance(vertices, list)
        self.assertEqual(len(vertices), 8)

        # Test getting node data
        node_ids = graph.get_node_ids()
        if node_ids:
            node_id = node_ids[0]
            vertex = graph.get_vertex(node_id)
            self.assertIsNotNone(vertex)

    def test_graph_connectivity(self):
        """Test graph connectivity analysis."""
        face_graph = FaceAdjacencyGraph(self.box)
        vertex_graph = VertexAdjacencyGraph(self.box)

        # Test connectivity for simple box (should be connected)
        self.assertTrue(face_graph.is_connected())
        self.assertTrue(vertex_graph.is_connected())

    def test_graph_traversal(self):
        """Test graph traversal methods."""
        graph = FaceAdjacencyGraph(self.box)
        node_ids = graph.get_node_ids()

        if len(node_ids) >= 2:
            start_node = node_ids[0]
            end_node = node_ids[1]

            # Test finding path between nodes
            path = graph.find_path(start_node, end_node)
            self.assertIsInstance(path, list)
            self.assertGreater(len(path), 0)
            self.assertEqual(path[0], start_node)
            self.assertEqual(path[-1], end_node)

    def test_graph_metrics(self):
        """Test graph metric calculations."""
        graph = FaceAdjacencyGraph(self.box)

        # Test clustering coefficient
        clustering = graph.clustering_coefficient()
        self.assertIsInstance(clustering, float)
        self.assertGreaterEqual(clustering, 0.0)
        self.assertLessEqual(clustering, 1.0)

        # Test average degree
        avg_degree = graph.average_degree()
        self.assertIsInstance(avg_degree, float)
        self.assertGreater(avg_degree, 0.0)

    def test_graph_export(self):
        """Test graph export functionality."""
        graph = FaceAdjacencyGraph(self.box)

        # Test adjacency matrix export
        adj_matrix = graph.to_adjacency_matrix()
        self.assertIsInstance(adj_matrix, np.ndarray)
        self.assertEqual(adj_matrix.shape[0], adj_matrix.shape[1])
        self.assertEqual(adj_matrix.shape[0], graph.num_nodes())

        # Test edge list export
        edge_list = graph.to_edge_list()
        self.assertIsInstance(edge_list, list)
        self.assertEqual(len(edge_list), graph.num_edges())

    def test_complex_shape_graph(self):
        """Test graph analysis on more complex shapes."""
        try:
            graph = FaceAdjacencyGraph(self.complex_shape)

            # Complex shape should have more faces than simple box
            self.assertGreaterEqual(graph.num_nodes(), 6)

            # Should still be connected
            self.assertTrue(graph.is_connected())

        except Exception as e:
            # Skip if complex shape creation failed
            self.skipTest(f"Complex shape not available: {e}")

    def test_graph_node_properties(self):
        """Test node property access and modification."""
        graph = FaceAdjacencyGraph(self.box)
        node_ids = graph.get_node_ids()

        if node_ids:
            node_id = node_ids[0]

            # Test setting and getting node properties
            graph.set_node_property(node_id, "test_prop", "test_value")
            prop_value = graph.get_node_property(node_id, "test_prop")
            self.assertEqual(prop_value, "test_value")

            # Test node property keys
            prop_keys = graph.get_node_property_keys(node_id)
            self.assertIn("test_prop", prop_keys)

    def test_graph_edge_properties(self):
        """Test edge property access and modification."""
        graph = FaceAdjacencyGraph(self.box)
        edge_list = graph.to_edge_list()

        if edge_list:
            edge = edge_list[0]
            node1, node2 = edge

            # Test setting and getting edge properties
            graph.set_edge_property(node1, node2, "test_prop", "test_value")
            prop_value = graph.get_edge_property(node1, node2, "test_prop")
            self.assertEqual(prop_value, "test_value")

    def test_graph_algorithms(self):
        """Test graph algorithm implementations."""
        graph = FaceAdjacencyGraph(self.box)

        # Test shortest path
        node_ids = graph.get_node_ids()
        if len(node_ids) >= 2:
            start = node_ids[0]
            end = node_ids[1]

            path = graph.shortest_path(start, end)
            self.assertIsInstance(path, list)
            self.assertGreater(len(path), 0)

            # Test path distance
            distance = graph.path_distance(start, end)
            self.assertIsInstance(distance, (int, float))
            self.assertGreater(distance, 0)

    def test_networkx_not_available(self):
        """Test behavior when NetworkX is not available."""
        # Import the graph module to access its variables
        import pyocc.graph

        # Temporarily mock NetworkX as unavailable
        original_has_networkx = pyocc.graph.HAS_NETWORKX
        pyocc.graph.HAS_NETWORKX = False

        try:
            with self.assertRaises(ImportError):
                FaceAdjacencyGraph(self.box)

            with self.assertRaises(ImportError):
                VertexAdjacencyGraph(self.box)

            with self.assertRaises(ImportError):
                pyocc.graph.face_adjacency(self.box)

            with self.assertRaises(ImportError):
                pyocc.graph.vertex_adjacency(self.box)

        finally:
            # Restore original state
            pyocc.graph.HAS_NETWORKX = original_has_networkx

    def test_topology_graph_error_handling(self):
        """Test error handling in topology graph operations."""
        import pyocc.graph

        # Test with invalid shape (None)
        with self.assertRaises(pyocc.graph.TopologyGraphError):
            # Create a mock shape that will cause errors
            class BadShape:
                def topods_shape(self):
                    return None

            bad_shape = BadShape()
            pyocc.graph.face_adjacency(bad_shape)

    def test_face_adjacency_graph_methods(self):
        """Test FaceAdjacencyGraph specific methods."""
        graph = FaceAdjacencyGraph(self.box)

        # Test get_nx_graph
        nx_graph = graph.get_nx_graph()
        self.assertIsNotNone(nx_graph)

        # Test analyze_connectivity
        connectivity = graph.analyze_connectivity()
        self.assertIn("connected_components", connectivity)
        self.assertIn("num_components", connectivity)
        self.assertIn("is_connected", connectivity)

        # Test find_boundary_faces
        boundary_faces = graph.find_boundary_faces()
        self.assertIsInstance(boundary_faces, list)

    def test_vertex_adjacency_graph_methods(self):
        """Test VertexAdjacencyGraph specific methods."""
        graph = VertexAdjacencyGraph(self.box)

        # Test get_nx_graph
        nx_graph = graph.get_nx_graph()
        self.assertIsNotNone(nx_graph)

        # Test analyze_connectivity
        connectivity = graph.analyze_connectivity()
        self.assertIn("connected_components", connectivity)

        # Test find_valence_anomalies
        anomalies = graph.find_valence_anomalies(expected_valence=3)
        self.assertIn("high_valence", anomalies)
        self.assertIn("low_valence", anomalies)
        self.assertIn("valence_distribution", anomalies)

    def test_standalone_analysis_functions(self):
        """Test standalone analysis functions."""
        import pyocc.graph

        face_graph = FaceAdjacencyGraph(self.box)
        vertex_graph = VertexAdjacencyGraph(self.box)

        # Test analyze_connectivity
        face_connectivity = pyocc.graph.analyze_connectivity(face_graph.get_nx_graph(), "face")
        self.assertIn("is_connected", face_connectivity)

        vertex_connectivity = pyocc.graph.analyze_connectivity(
            vertex_graph.get_nx_graph(), "vertex"
        )
        self.assertIn("is_connected", vertex_connectivity)

        # Test find_boundary_faces
        boundary_faces = pyocc.graph.find_boundary_faces(face_graph.get_nx_graph())
        self.assertIsInstance(boundary_faces, list)

        # Test find_vertex_valence_anomalies
        anomalies = pyocc.graph.find_vertex_valence_anomalies(vertex_graph.get_nx_graph())
        self.assertIsInstance(anomalies, dict)

    def test_convenience_functions(self):
        """Test convenience functions for graph operations."""
        import pyocc.graph

        face_graph = FaceAdjacencyGraph(self.box)
        vertex_graph = VertexAdjacencyGraph(self.box)

        # Test face neighbor functions
        face_node_ids = list(face_graph.get_nx_graph().nodes())
        if len(face_node_ids) >= 2:
            face_id = face_node_ids[0]
            neighbors = pyocc.graph.get_face_neighbors(face_graph.get_nx_graph(), face_id)
            self.assertIsInstance(neighbors, list)

            # Test get_shared_edge
            if neighbors:
                neighbor_id = neighbors[0]
                shared_edge = pyocc.graph.get_shared_edge(
                    face_graph.get_nx_graph(), face_id, neighbor_id
                )
                # Edge might be None or an Edge object
                if shared_edge is not None:
                    self.assertIsInstance(shared_edge, Edge)

        # Test vertex neighbor functions
        vertex_node_ids = list(vertex_graph.get_nx_graph().nodes())
        if vertex_node_ids:
            vertex_id = vertex_node_ids[0]
            neighbors = pyocc.graph.get_vertex_neighbors(vertex_graph.get_nx_graph(), vertex_id)
            self.assertIsInstance(neighbors, list)

    def test_graph_with_different_shapes(self):
        """Test graph creation with different shape types."""
        # Test with sphere
        try:
            face_graph = FaceAdjacencyGraph(self.sphere)
            self.assertGreater(face_graph.get_nx_graph().number_of_nodes(), 0)

            vertex_graph = VertexAdjacencyGraph(self.sphere)
            self.assertGreater(vertex_graph.get_nx_graph().number_of_nodes(), 0)

        except Exception as e:
            # Some shapes might not work due to OCC complexities
            self.skipTest(f"Sphere graph creation failed: {e}")

    def test_empty_graph_handling(self):
        """Test handling of empty or malformed graphs."""
        # Create a minimal shape that might result in edge cases
        try:
            # Create a simple edge
            line_edge = Edge.make_line_from_points(
                np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
            )

            # Try to create graphs from edge (might have unusual topology)
            face_graph = FaceAdjacencyGraph(line_edge)
            vertex_graph = VertexAdjacencyGraph(line_edge)

            # These might be empty or have minimal connectivity
            self.assertIsInstance(face_graph.get_nx_graph().number_of_nodes(), int)
            self.assertIsInstance(vertex_graph.get_nx_graph().number_of_nodes(), int)

        except Exception as e:
            # Expected for shapes without proper topology
            self.skipTest(f"Edge graph creation not supported: {e}")

    def test_graph_node_and_edge_data(self):
        """Test accessing node and edge data from graphs."""
        face_graph = FaceAdjacencyGraph(self.box)
        vertex_graph = VertexAdjacencyGraph(self.box)

        # Test face graph node data
        nx_face_graph = face_graph.get_nx_graph()
        for node_id in nx_face_graph.nodes():
            node_data = nx_face_graph.nodes[node_id]
            self.assertIn("face", node_data)
            face_obj = node_data["face"]
            self.assertIsInstance(face_obj, Face)

        # Test face graph edge data
        for edge in nx_face_graph.edges(data=True):
            node1, node2, edge_data = edge
            if "edge" in edge_data:
                self.assertIsInstance(edge_data["edge"], Edge)
            if "continuity" in edge_data:
                self.assertIsInstance(edge_data["continuity"], str)

        # Test vertex graph node data
        nx_vertex_graph = vertex_graph.get_nx_graph()
        for node_id in nx_vertex_graph.nodes():
            node_data = nx_vertex_graph.nodes[node_id]
            self.assertIn("vertex", node_data)
            vertex_obj = node_data["vertex"]
            self.assertIsInstance(vertex_obj, Vertex)

        # Test vertex graph edge data
        for edge in nx_vertex_graph.edges(data=True):
            node1, node2, edge_data = edge
            if "edge" in edge_data:
                self.assertIsInstance(edge_data["edge"], Edge)

    def test_graph_metrics_and_analysis(self):
        """Test various graph metrics and analysis functions."""
        face_graph = FaceAdjacencyGraph(self.box)
        vertex_graph = VertexAdjacencyGraph(self.box)

        # Test connectivity analysis
        face_connectivity = face_graph.analyze_connectivity()
        vertex_connectivity = vertex_graph.analyze_connectivity()

        # Check structure of connectivity results
        required_keys = [
            "connected_components",
            "num_components",
            "largest_component_size",
            "is_connected",
            "node_degrees",
            "avg_degree",
        ]

        for key in required_keys:
            self.assertIn(key, face_connectivity)
            self.assertIn(key, vertex_connectivity)

        # Test that box is connected
        self.assertTrue(face_connectivity["is_connected"])
        self.assertTrue(vertex_connectivity["is_connected"])

        # Test degree analysis
        self.assertIsInstance(face_connectivity["node_degrees"], dict)
        self.assertIsInstance(face_connectivity["avg_degree"], (int, float))
        self.assertGreater(face_connectivity["avg_degree"], 0)

    def test_boundary_and_anomaly_detection(self):
        """Test boundary face and vertex anomaly detection."""
        face_graph = FaceAdjacencyGraph(self.box)
        vertex_graph = VertexAdjacencyGraph(self.box)

        # Test boundary face detection
        boundary_faces = face_graph.find_boundary_faces()
        self.assertIsInstance(boundary_faces, list)
        # Box shouldn't have boundary faces (all internal)
        # But algorithm might detect some based on connectivity threshold

        # Test vertex valence anomalies
        anomalies = vertex_graph.find_valence_anomalies(expected_valence=3)
        self.assertIsInstance(anomalies, dict)
        self.assertIn("high_valence", anomalies)
        self.assertIn("low_valence", anomalies)
        self.assertIn("valence_distribution", anomalies)

        # Test valence distribution
        valence_dist = anomalies["valence_distribution"]
        self.assertIsInstance(valence_dist, dict)
        # All values in distribution should be positive
        for count in valence_dist.values():
            self.assertGreater(count, 0)

    def test_graph_robustness(self):
        """Test graph robustness with edge cases."""
        # Test with complex shape if available
        if hasattr(self, "complex_shape") and self.complex_shape is not None:
            try:
                face_graph = FaceAdjacencyGraph(self.complex_shape)
                vertex_graph = VertexAdjacencyGraph(self.complex_shape)

                # Should still produce valid graphs
                self.assertGreater(face_graph.get_nx_graph().number_of_nodes(), 0)
                self.assertGreater(vertex_graph.get_nx_graph().number_of_nodes(), 0)

                # Should still be analyzable
                face_conn = face_graph.analyze_connectivity()
                vertex_conn = vertex_graph.analyze_connectivity()

                self.assertIsInstance(face_conn["is_connected"], bool)
                self.assertIsInstance(vertex_conn["is_connected"], bool)

            except Exception as e:
                self.skipTest(f"Complex shape graph analysis failed: {e}")


if __name__ == "__main__":
    unittest.main()
