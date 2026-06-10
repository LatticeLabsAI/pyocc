"""
Topological graph analysis for pyocc.

This module converts CAD topology into NetworkX graphs for advanced analysis,
including face adjacency and vertex adjacency graphs.
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import logging

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    nx = None

from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_ListIteratorOfListOfShape
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCC.Core.TopoDS import topods


class TopologyGraphError(Exception):
    """Exception raised for topology graph operations."""
    pass


def _require_networkx():
    """Check if NetworkX is available and raise an error if not."""
    if not HAS_NETWORKX:
        raise ImportError(
            "NetworkX is required for graph analysis. "
            "Install it with: pip install networkx"
        )


def face_adjacency(shape):
    """
    Create a graph where nodes are faces and edges represent adjacency.

    Args:
        shape: pyocc shape object (Solid, Shell, or Compound)

    Returns:
        networkx.Graph: Graph where:
            - Nodes are face indices with 'face' attribute containing the Face object
            - Edges connect adjacent faces with 'edge' attribute containing the shared Edge object
            - Edge attributes include 'continuity' information

    Raises:
        ImportError: If NetworkX is not installed
        TopologyGraphError: If face adjacency analysis fails
    """
    _require_networkx()

    graph = nx.Graph()

    try:
        # Get the underlying OCC shape
        occ_shape = shape.topods_shape()

        # Create mapping from edges to adjacent faces using new API
        edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
        topexp.MapShapesAndAncestors(
            occ_shape,
            TopAbs_EDGE,
            TopAbs_FACE,
            edge_face_map
        )

        # Collect all faces and assign indices
        face_explorer = TopExp_Explorer(occ_shape, TopAbs_FACE)
        faces = []
        face_to_index = {}

        face_index = 0
        while face_explorer.More():
            face_shape = face_explorer.Current()

            # Import Face class here to avoid circular imports
            from pyocc.face import Face
            face_obj = Face(topods.Face(face_shape))
            faces.append(face_obj)
            face_to_index[face_shape] = face_index

            # Add node to graph
            graph.add_node(face_index, face=face_obj)

            face_index += 1
            face_explorer.Next()

        # Process each edge to find adjacent faces
        # Use Size() method to get the number of entries
        map_size = edge_face_map.Size()
        for i in range(1, map_size + 1):
            try:
                edge_shape = edge_face_map.FindKey(i)
                face_list = edge_face_map.FindFromIndex(i)

                # Convert face list to Python list using iterator
                adjacent_face_shapes = []
                iterator = TopTools_ListIteratorOfListOfShape(face_list)
                while iterator.More():
                    adjacent_face_shapes.append(iterator.Value())
                    iterator.Next()

                # If we have exactly 2 adjacent faces, add an edge to the graph
                if len(adjacent_face_shapes) == 2:
                    face1_shape, face2_shape = adjacent_face_shapes

                    if face1_shape in face_to_index and face2_shape in face_to_index:
                        face1_idx = face_to_index[face1_shape]
                        face2_idx = face_to_index[face2_shape]

                        # Import Edge class here to avoid circular imports
                        from pyocc.edge import Edge
                        edge_obj = Edge(topods.Edge(edge_shape))

                        # Calculate edge continuity if possible
                        continuity = "unknown"
                        try:
                            face1_obj = faces[face1_idx]
                            face2_obj = faces[face2_idx]
                            continuity = edge_obj.continuity(face1_obj, face2_obj)
                        except:
                            pass

                        # Add edge to graph with attributes
                        graph.add_edge(
                            face1_idx,
                            face2_idx,
                            edge=edge_obj,
                            continuity=continuity
                        )
            except:
                # Skip this edge if we can't process it
                continue

    except Exception as e:
        raise TopologyGraphError(f"Failed to create face adjacency graph: {e}")

    return graph


def vertex_adjacency(shape):
    """
    Create a graph where nodes are vertices and edges represent connections.

    Args:
        shape: pyocc shape object (Solid, Shell, Compound, etc.)

    Returns:
        networkx.Graph: Graph where:
            - Nodes are vertex indices with 'vertex' attribute containing the Vertex object
            - Edges connect vertices that share a common edge
            - Edge attributes include 'edge' containing the connecting Edge object

    Raises:
        ImportError: If NetworkX is not installed
        TopologyGraphError: If vertex adjacency analysis fails
    """
    _require_networkx()

    graph = nx.Graph()

    try:
        # Get the underlying OCC shape
        occ_shape = shape.topods_shape()

        # Collect unique vertices and assign indices
        vertex_explorer = TopExp_Explorer(occ_shape, TopAbs_VERTEX)
        vertices = []
        vertex_to_index = {}
        vertex_hash_to_index = {}  # Use hash to avoid duplicates

        vertex_index = 0
        while vertex_explorer.More():
            vertex_shape = vertex_explorer.Current()

            # Check if we've already seen this vertex (using shape hash)
            vertex_hash = vertex_shape.__hash__()
            if vertex_hash in vertex_hash_to_index:
                vertex_explorer.Next()
                continue

            # Import Vertex class here to avoid circular imports
            from pyocc.vertex import Vertex
            vertex_obj = Vertex(topods.Vertex(vertex_shape))
            vertices.append(vertex_obj)
            vertex_to_index[vertex_shape] = vertex_index
            vertex_hash_to_index[vertex_hash] = vertex_index

            # Add node to graph
            graph.add_node(vertex_index, vertex=vertex_obj)

            vertex_index += 1
            vertex_explorer.Next()

        # Process each edge to connect adjacent vertices
        edge_explorer = TopExp_Explorer(occ_shape, TopAbs_EDGE)
        while edge_explorer.More():
            edge_shape = edge_explorer.Current()

            # Get vertices of this edge
            vertex_explorer_edge = TopExp_Explorer(edge_shape, TopAbs_VERTEX)
            edge_vertices = []

            while vertex_explorer_edge.More():
                vertex_shape = vertex_explorer_edge.Current()

                # Find the index for this vertex using hash lookup
                vertex_hash = vertex_shape.__hash__()
                if vertex_hash in vertex_hash_to_index:
                    vertex_idx = vertex_hash_to_index[vertex_hash]
                    if vertex_idx not in edge_vertices:  # Avoid duplicates
                        edge_vertices.append(vertex_idx)

                vertex_explorer_edge.Next()

            # Connect vertices if we have exactly 2 (typical for an edge)
            if len(edge_vertices) == 2:
                vertex1_idx, vertex2_idx = edge_vertices

                # Only add edge if it doesn't already exist
                if not graph.has_edge(vertex1_idx, vertex2_idx):
                    # Import Edge class here to avoid circular imports
                    from pyocc.edge import Edge
                    edge_obj = Edge(topods.Edge(edge_shape))

                    # Add edge to graph
                    graph.add_edge(
                        vertex1_idx,
                        vertex2_idx,
                        edge=edge_obj
                    )

            edge_explorer.Next()

    except Exception as e:
        raise TopologyGraphError(f"Failed to create vertex adjacency graph: {e}")

    return graph


def analyze_connectivity(graph, node_attribute="face"):
    """
    Analyze connectivity properties of a topology graph.

    Args:
        graph: NetworkX graph (from face_adjacency or vertex_adjacency)
        node_attribute: Name of the node attribute containing the geometric object

    Returns:
        Dict containing:
            - 'connected_components': List of connected component node sets
            - 'num_components': Number of connected components
            - 'largest_component_size': Size of largest connected component
            - 'is_connected': True if graph is fully connected
            - 'node_degrees': Dictionary of node degrees
            - 'avg_degree': Average node degree
    """
    _require_networkx()

    # Connected components analysis
    components = list(nx.connected_components(graph))
    num_components = len(components)
    largest_component_size = max(len(comp) for comp in components) if components else 0
    is_connected = num_components == 1

    # Degree analysis
    node_degrees = dict(graph.degree())
    avg_degree = sum(node_degrees.values()) / len(node_degrees) if node_degrees else 0

    return {
        'connected_components': components,
        'num_components': num_components,
        'largest_component_size': largest_component_size,
        'is_connected': is_connected,
        'node_degrees': node_degrees,
        'avg_degree': avg_degree
    }


def find_boundary_faces(face_graph):
    """
    Find boundary faces in a face adjacency graph.

    Args:
        face_graph: NetworkX graph from face_adjacency()

    Returns:
        List of face indices that are on the boundary (have fewer neighbors)
    """
    _require_networkx()

    boundary_faces = []
    degrees = dict(face_graph.degree())

    # Find faces with low connectivity (potential boundary faces)
    if degrees:
        avg_degree = sum(degrees.values()) / len(degrees)
        threshold = avg_degree * 0.5  # Faces with less than half average connectivity

        for face_idx, degree in degrees.items():
            if degree < threshold:
                boundary_faces.append(face_idx)

    return boundary_faces


def find_vertex_valence_anomalies(vertex_graph, expected_valence=4):
    """
    Find vertices with unusual valence (number of connected edges).

    Args:
        vertex_graph: NetworkX graph from vertex_adjacency()
        expected_valence: Expected number of edges per vertex for regular topology

    Returns:
        Dict containing:
            - 'high_valence': List of vertex indices with high valence
            - 'low_valence': List of vertex indices with low valence
            - 'valence_distribution': Dictionary of valence counts
    """
    _require_networkx()

    degrees = dict(vertex_graph.degree())

    high_valence = []
    low_valence = []
    valence_distribution = {}

    for vertex_idx, valence in degrees.items():
        # Count valence distribution
        if valence not in valence_distribution:
            valence_distribution[valence] = 0
        valence_distribution[valence] += 1

        # Classify anomalies
        if valence > expected_valence + 1:
            high_valence.append(vertex_idx)
        elif valence < expected_valence - 1:
            low_valence.append(vertex_idx)

    return {
        'high_valence': high_valence,
        'low_valence': low_valence,
        'valence_distribution': valence_distribution
    }


# Convenience functions for common graph operations
def get_face_neighbors(face_graph, face_index):
    """Get the neighboring faces of a given face."""
    _require_networkx()
    return list(face_graph.neighbors(face_index))


def get_vertex_neighbors(vertex_graph, vertex_index):
    """Get the neighboring vertices of a given vertex."""
    _require_networkx()
    return list(vertex_graph.neighbors(vertex_index))


def get_shared_edge(face_graph, face1_index, face2_index):
    """Get the edge shared between two adjacent faces."""
    _require_networkx()
    if face_graph.has_edge(face1_index, face2_index):
        return face_graph[face1_index][face2_index].get('edge')
    return None


class TopologyGraph:
    """Base class for topology graphs."""

    def __init__(self, shape):
        """
        Initialize a topology graph.

        Args:
            shape: pyocc shape object
        """
        _require_networkx()
        self.shape = shape
        self.graph = None

    def get_nx_graph(self):
        """
        Get the underlying NetworkX graph.

        Returns:
            networkx.Graph: The NetworkX graph representation
        """
        return self.graph

    def analyze_connectivity(self):
        """
        Analyze connectivity properties of the graph.

        Returns:
            Dict: Connectivity analysis results
        """
        return analyze_connectivity(self.graph)

    def num_nodes(self):
        """Get the number of nodes in the graph."""
        return self.graph.number_of_nodes()

    def num_edges(self):
        """Get the number of edges in the graph."""
        return self.graph.number_of_edges()

    def get_node_ids(self):
        """Get list of all node IDs."""
        return list(self.graph.nodes())

    def node_degree(self, node_id):
        """Get the degree (number of connections) of a node."""
        return self.graph.degree(node_id)

    def get_neighbors(self, node_id):
        """Get neighboring nodes of a given node."""
        return list(self.graph.neighbors(node_id))

    def is_connected(self):
        """Check if the graph is fully connected."""
        return nx.is_connected(self.graph)

    def find_path(self, start_node, end_node):
        """Find a path between two nodes."""
        try:
            return nx.shortest_path(self.graph, start_node, end_node)
        except nx.NetworkXNoPath:
            return []

    def shortest_path(self, start_node, end_node):
        """Find shortest path between two nodes."""
        return self.find_path(start_node, end_node)

    def path_distance(self, start_node, end_node):
        """Get the distance (number of hops) between two nodes."""
        try:
            return nx.shortest_path_length(self.graph, start_node, end_node)
        except nx.NetworkXNoPath:
            return float('inf')

    def clustering_coefficient(self):
        """Calculate average clustering coefficient."""
        clustering = nx.clustering(self.graph)
        return sum(clustering.values()) / len(clustering) if clustering else 0.0

    def average_degree(self):
        """Calculate average node degree."""
        degrees = dict(self.graph.degree())
        return sum(degrees.values()) / len(degrees) if degrees else 0.0

    def to_adjacency_matrix(self):
        """Export graph as adjacency matrix."""
        return nx.adjacency_matrix(self.graph).toarray()

    def to_edge_list(self):
        """Export graph as edge list."""
        return list(self.graph.edges())

    def set_node_property(self, node_id, key, value):
        """Set a property on a node."""
        self.graph.nodes[node_id][key] = value

    def get_node_property(self, node_id, key, default=None):
        """Get a property from a node."""
        return self.graph.nodes[node_id].get(key, default)

    def get_node_property_keys(self, node_id):
        """Get all property keys for a node."""
        return list(self.graph.nodes[node_id].keys())

    def set_edge_property(self, node1, node2, key, value):
        """Set a property on an edge."""
        self.graph[node1][node2][key] = value

    def get_edge_property(self, node1, node2, key, default=None):
        """Get a property from an edge."""
        if self.graph.has_edge(node1, node2):
            return self.graph[node1][node2].get(key, default)
        return default


class FaceAdjacencyGraph(TopologyGraph):
    """
    Graph where nodes are faces and edges represent adjacency.

    Attributes:
        shape: Original pyocc shape
        graph: NetworkX graph representation
    """

    def __init__(self, shape):
        """
        Initialize a face adjacency graph.

        Args:
            shape: pyocc shape object (Solid, Shell, or Compound)
        """
        super().__init__(shape)
        self.graph = face_adjacency(shape)

    def get_faces(self):
        """Get all face objects from the graph."""
        faces = []
        for node_id in self.graph.nodes():
            face = self.graph.nodes[node_id].get('face')
            if face is not None:
                faces.append(face)
        return faces

    def get_face(self, node_id):
        """Get face object for a given node ID."""
        return self.graph.nodes[node_id].get('face')

    def get_face_neighbors(self, face_index):
        """
        Get the neighboring faces of a given face.

        Args:
            face_index: Index of the face

        Returns:
            List: Indices of neighboring faces
        """
        return get_face_neighbors(self.graph, face_index)

    def get_shared_edge(self, face1_index, face2_index):
        """
        Get the edge shared between two adjacent faces.

        Args:
            face1_index: Index of the first face
            face2_index: Index of the second face

        Returns:
            Edge: The shared edge, or None if faces aren't adjacent
        """
        return get_shared_edge(self.graph, face1_index, face2_index)

    def find_boundary_faces(self):
        """
        Find faces that are on the boundary.

        Returns:
            List: Indices of boundary faces
        """
        return find_boundary_faces(self.graph)


class VertexAdjacencyGraph(TopologyGraph):
    """
    Graph where nodes are vertices and edges represent connections.

    Attributes:
        shape: Original pyocc shape
        graph: NetworkX graph representation
    """

    def __init__(self, shape):
        """
        Initialize a vertex adjacency graph.

        Args:
            shape: pyocc shape object
        """
        super().__init__(shape)
        self.graph = vertex_adjacency(shape)

    def get_vertices(self):
        """Get all vertex objects from the graph."""
        vertices = []
        for node_id in self.graph.nodes():
            vertex = self.graph.nodes[node_id].get('vertex')
            if vertex is not None:
                vertices.append(vertex)
        return vertices

    def get_vertex(self, node_id):
        """Get vertex object for a given node ID."""
        return self.graph.nodes[node_id].get('vertex')

    def get_vertex_neighbors(self, vertex_index):
        """
        Get the neighboring vertices of a given vertex.

        Args:
            vertex_index: Index of the vertex

        Returns:
            List: Indices of neighboring vertices
        """
        return get_vertex_neighbors(self.graph, vertex_index)

    def find_valence_anomalies(self, expected_valence=4):
        """
        Find vertices with unusual valence.

        Args:
            expected_valence: Expected number of edges per vertex

        Returns:
            Dict: Valence anomaly analysis
        """
        return find_vertex_valence_anomalies(self.graph, expected_valence)
