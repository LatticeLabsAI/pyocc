"""
The entity mapper allows you to map between pyocc entities and integer
identifiers which can be used as indices into arrays of feature vectors
or the rows and columns of incidence matrices.

NOTE:

    Only oriented edges which are used by wires are included in the oriented
    edge map.  In the case of edges which are open (i.e. they are adjacent
    to a hole in the solid), only one oriented edge is present. Use the function

    EntityMapper.oriented_edge_exists(oriented_edge)

    to check if an oriented edge is used by a wire and known to the entity mapper.
"""

from collections import defaultdict

import numpy as np


class EntityMapper:
    """
    This class allows us to map between pyocc entities and integer
    identifiers which can be used as indices into arrays of feature vectors
    or the rows and columns of incidence matrices.
    """

    def __init__(self, solid=None):
        """
        Create a mapper object, optionally initializing with a solid

        Args:
            solid (pyocc.solid.Solid, optional): A single solid to initialize with.
                                                 If None, creates an empty mapper.
        """

        # Create the dictionaries which will map the
        # objects hash values to the indices.
        self.face_map = dict()
        self.wire_map = dict()
        self.edge_map = dict()
        self.oriented_edge_map = dict()
        self.vertex_map = dict()

        # Reverse mappings for entity lookup
        self.face_reverse_map = dict()
        self.wire_reverse_map = dict()
        self.edge_reverse_map = dict()
        self.vertex_reverse_map = dict()

        # Shape registry
        self.shape_registry = dict()  # shape_id -> shape
        self.shape_id_counter = 0

        # Property storage
        self.vertex_properties = defaultdict(
            lambda: defaultdict(dict)
        )  # shape_id -> vertex_id -> property_name -> value
        self.edge_properties = defaultdict(lambda: defaultdict(dict))
        self.face_properties = defaultdict(lambda: defaultdict(dict))

        # Connectivity data
        self.vertex_edge_connectivity = defaultdict(
            lambda: defaultdict(list)
        )  # shape_id -> vertex_id -> [edge_ids]
        self.edge_face_connectivity = defaultdict(
            lambda: defaultdict(list)
        )  # shape_id -> edge_id -> [face_ids]

        # Build the index lookup tables if solid is provided
        if solid is not None:
            self.register_shape(solid)

    # The following functions are the interface for
    # users of the class to access the indices
    # which will represent the Open Cascade entities

    def get_num_edges(self):
        """Get the total number of edges"""
        return len(self.edge_map.keys())

    def get_num_faces(self):
        """Get the total number of faces"""
        return len(self.face_map.keys())

    def get_num_vertices(self):
        """Get the total number of vertices"""
        return len(self.vertex_map.keys())

    def get_num_wires(self):
        """Get the total number of wires"""
        return len(self.wire_map.keys())

    def get_num_oriented_edges(self):
        """Get the total number of oriented edges"""
        return len(self.oriented_edge_map.keys())

    def face_index(self, face):
        """
        Find the index of a face
        """
        h = self._get_hash(face)
        return self.face_map[h]

    def wire_index(self, wire):
        """
        Find the index of a wire
        """
        h = self._get_hash(wire)
        return self.wire_map[h]

    def edge_index(self, edge):
        """
        Find the index of an edge
        """
        h = self._get_hash(edge)
        return self.edge_map[h]

    def oriented_edge_index(self, oriented_edge):
        """
        Find the index of a oriented edge.  i.e. a coedge
        """
        h = self._get_hash(oriented_edge)
        is_reversed = oriented_edge.reversed()
        tup = (h, is_reversed)
        return self.oriented_edge_map[tup]

    def oriented_edge_exists(self, oriented_edge):
        """
        Check if an oriented edge is used by a wire and known to the entity mapper
        """
        h = self._get_hash(oriented_edge)
        is_reversed = oriented_edge.reversed()
        tup = (h, is_reversed)
        return tup in self.oriented_edge_map

    def vertex_index(self, vertex):
        """
        Find the index of a vertex
        """
        h = self._get_hash(vertex)
        return self.vertex_map[h]

    def register_shape(self, shape):
        """
        Register a shape with the mapper.

        Args:
            shape: The shape to register (solid, face, edge, etc.)

        Returns:
            int: Shape ID for the registered shape
        """
        # Check if shape is already registered
        shape_hash = hash(shape)
        for shape_id, registered_shape in self.shape_registry.items():
            if hash(registered_shape) == shape_hash:
                return shape_id

        # Register new shape
        shape_id = self.shape_id_counter
        self.shape_id_counter += 1
        self.shape_registry[shape_id] = shape

        from pyocc.solid import Solid

        if isinstance(shape, Solid):
            # If it's a solid, append all its entities
            self._append_faces(shape, shape_id)
            self._append_wires(shape, shape_id)
            self._append_edges(shape, shape_id)
            self._append_oriented_edges(shape, shape_id)
            self._append_vertices(shape, shape_id)
            self._build_connectivity(shape, shape_id)

        return shape_id

    def unregister_shape(self, shape_id):
        """
        Unregister a shape from the mapper.

        Args:
            shape_id (int): The shape ID to unregister
        """
        if shape_id in self.shape_registry:
            del self.shape_registry[shape_id]
            # Clean up property storage
            if shape_id in self.vertex_properties:
                del self.vertex_properties[shape_id]
            if shape_id in self.edge_properties:
                del self.edge_properties[shape_id]
            if shape_id in self.face_properties:
                del self.face_properties[shape_id]
            # Clean up connectivity data
            if shape_id in self.vertex_edge_connectivity:
                del self.vertex_edge_connectivity[shape_id]
            if shape_id in self.edge_face_connectivity:
                del self.edge_face_connectivity[shape_id]

    # Array access methods
    def get_vertex_array(self, shape_id):
        """Get vertex positions as numpy array"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            raise ValueError(f"Shape ID {shape_id} not found")

        vertices = list(shape.vertices())
        vertex_array = np.zeros((len(vertices), 3))

        for i, vertex in enumerate(vertices):
            point = vertex.point()
            vertex_array[i] = point

        return vertex_array

    def get_edge_array(self, shape_id):
        """Get edge connectivity as numpy array (each edge connects 2 vertices)"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            raise ValueError(f"Shape ID {shape_id} not found")

        edges = list(shape.edges())
        edge_array = np.zeros((len(edges), 2), dtype=int)

        for i, edge in enumerate(edges):
            start_vertex = edge.start_vertex()
            end_vertex = edge.end_vertex()

            start_idx = self.vertex_index(start_vertex)
            end_idx = self.vertex_index(end_vertex)

            edge_array[i] = [start_idx, end_idx]

        return edge_array

    def get_face_array(self, shape_id):
        """Get triangulated face data as numpy array"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            raise ValueError(f"Shape ID {shape_id} not found")

        # Get triangulation from the shape
        triangles_data = shape.get_triangles()
        if triangles_data is None:
            return np.array([]).reshape(0, 3)

        vertices, triangles = triangles_data
        return triangles.astype(int)

    # Entity lookup methods
    def get_vertex_id(self, shape_id, vertex):
        """Get vertex ID for a given vertex entity"""
        return self.vertex_index(vertex)

    def get_edge_id(self, shape_id, edge):
        """Get edge ID for a given edge entity"""
        return self.edge_index(edge)

    def get_face_id(self, shape_id, face):
        """Get face ID for a given face entity"""
        return self.face_index(face)

    def get_vertex_by_id(self, shape_id, vertex_id):
        """Get vertex entity by its ID"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            return None

        vertices = list(shape.vertices())
        if 0 <= vertex_id < len(vertices):
            return vertices[vertex_id]
        return None

    def get_edge_by_id(self, shape_id, edge_id):
        """Get edge entity by its ID"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            return None

        edges = list(shape.edges())
        if 0 <= edge_id < len(edges):
            return edges[edge_id]
        return None

    def get_face_by_id(self, shape_id, face_id):
        """Get face entity by its ID"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            return None

        faces = list(shape.faces())
        if 0 <= face_id < len(faces):
            return faces[face_id]
        return None

    # Property management
    def set_vertex_property(self, shape_id, vertex_id, property_name, value):
        """Set a property for a vertex"""
        self.vertex_properties[shape_id][vertex_id][property_name] = value

    def get_vertex_property(self, shape_id, vertex_id, property_name):
        """Get a property for a vertex"""
        return self.vertex_properties[shape_id][vertex_id].get(property_name)

    def set_vertex_properties_batch(self, shape_id, vertex_ids, property_name, values):
        """Set properties for multiple vertices"""
        for vertex_id, value in zip(vertex_ids, values, strict=True):
            self.set_vertex_property(shape_id, vertex_id, property_name, value)

    def get_vertex_properties_batch(self, shape_id, vertex_ids, property_name):
        """Get properties for multiple vertices"""
        return [
            self.get_vertex_property(shape_id, vertex_id, property_name) for vertex_id in vertex_ids
        ]

    # Geometric data access
    def get_vertex_positions(self, shape_id):
        """Get vertex positions as numpy array"""
        return self.get_vertex_array(shape_id)

    def get_edge_vectors(self, shape_id):
        """Get edge direction vectors as numpy array"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            raise ValueError(f"Shape ID {shape_id} not found")

        edges = list(shape.edges())
        edge_vectors = np.zeros((len(edges), 3))

        for i, edge in enumerate(edges):
            start_point = edge.start_vertex().point()
            end_point = edge.end_vertex().point()
            edge_vectors[i] = end_point - start_point

        return edge_vectors

    def get_face_normals(self, shape_id):
        """Get face normal vectors as numpy array"""
        shape = self.shape_registry.get(shape_id)
        if shape is None:
            raise ValueError(f"Shape ID {shape_id} not found")

        faces = list(shape.faces())
        face_normals = np.zeros((len(faces), 3))

        for i, face in enumerate(faces):
            # Get normal at center of face UV bounds
            uv_bounds = face.uv_bounds()
            u_min, v_min = uv_bounds.min[0], uv_bounds.min[1]
            u_max, v_max = uv_bounds.max[0], uv_bounds.max[1]
            u_center = (u_min + u_max) / 2
            v_center = (v_min + v_max) / 2
            normal = face.normal(np.array([u_center, v_center]))
            face_normals[i] = normal

        return face_normals

    # Connectivity queries
    def get_vertex_edges(self, shape_id, vertex_id):
        """Get edges connected to a vertex"""
        return self.vertex_edge_connectivity[shape_id].get(vertex_id, [])

    def get_edge_faces(self, shape_id, edge_id):
        """Get faces adjacent to an edge"""
        return self.edge_face_connectivity[shape_id].get(edge_id, [])

    # Serialization support
    def serialize(self):
        """Serialize mapper state to dictionary"""
        return {
            "vertex_properties": dict(self.vertex_properties),
            "edge_properties": dict(self.edge_properties),
            "face_properties": dict(self.face_properties),
            "shape_id_counter": self.shape_id_counter,
        }

    def deserialize(self, data):
        """Deserialize mapper state from dictionary"""
        self.vertex_properties = defaultdict(
            lambda: defaultdict(dict), data.get("vertex_properties", {})
        )
        self.edge_properties = defaultdict(
            lambda: defaultdict(dict), data.get("edge_properties", {})
        )
        self.face_properties = defaultdict(
            lambda: defaultdict(dict), data.get("face_properties", {})
        )
        self.shape_id_counter = data.get("shape_id_counter", 0)

    # Alternative naming for serialization methods
    def to_dict(self):
        """Export mapper state to dictionary"""
        return self.serialize()

    def from_dict(self, data):
        """Import mapper state from dictionary"""
        return self.deserialize(data)

    # These functions are used internally to build the map

    def _get_hash(self, ent):
        """Get hash value for an entity based on geometric properties"""
        try:
            # For vertices, use geometric coordinates
            if hasattr(ent, "point"):
                coords = ent.point()
                rounded_coords = tuple(np.round(coords, decimals=12))
                return hash(rounded_coords)

            # For edges, use start and end points plus length
            elif (
                hasattr(ent, "start_vertex")
                and hasattr(ent, "end_vertex")
                and hasattr(ent, "length")
            ):
                try:
                    start_pt = ent.start_vertex().point()
                    end_pt = ent.end_vertex().point()
                    length = ent.length()

                    # Round coordinates and length to avoid precision issues
                    start_rounded = tuple(np.round(start_pt, decimals=12))
                    end_rounded = tuple(np.round(end_pt, decimals=12))
                    length_rounded = round(length, 12)

                    # Create a more unique hash by including direction vector and midpoint
                    direction = end_pt - start_pt
                    if length > 0:  # Avoid division by zero
                        direction = direction / length  # Normalize
                    direction_rounded = tuple(np.round(direction, decimals=12))

                    midpoint = (start_pt + end_pt) / 2
                    midpoint_rounded = tuple(np.round(midpoint, decimals=12))

                    # Create a tuple combining all geometric properties to ensure uniqueness
                    edge_properties = (
                        start_rounded,
                        end_rounded,
                        direction_rounded,
                        midpoint_rounded,
                        length_rounded,
                    )

                    return hash(edge_properties)
                except Exception:
                    # If geometric methods fail, use the actual underlying OCC shape's address
                    # This should be more consistent than Python wrapper object addresses
                    try:
                        occ_shape = ent.topods_shape()
                        # Use the TShape's address which should be consistent for the same geometric shape
                        tshape_addr = occ_shape.TShape().__repr__()
                        return hash(tshape_addr)
                    except Exception:
                        return hash(str(ent))

            # For faces, use center of mass and area
            elif hasattr(ent, "center_of_mass") and hasattr(ent, "area"):
                try:
                    center = ent.center_of_mass()
                    area = ent.area()

                    center_rounded = tuple(np.round(center, decimals=12))
                    area_rounded = round(area, 12)

                    return hash((center_rounded, area_rounded))
                except Exception:
                    # Fallback for faces that can't compute center/area
                    try:
                        occ_shape = ent.topods_shape()
                        tshape_addr = occ_shape.TShape().__repr__()
                        return hash(tshape_addr)
                    except Exception:
                        return hash(str(ent))

            # Fallback: use TShape address for consistency
            try:
                occ_shape = ent.topods_shape()
                tshape_addr = occ_shape.TShape().__repr__()
                return hash(tshape_addr)
            except Exception:
                return hash(str(ent))

        except (AttributeError, Exception):
            # Final fallback to string representation
            return hash(str(ent))

    def _append_faces(self, solid, shape_id):
        """Add all faces from solid to the face map"""
        faces = solid.faces()
        for face in faces:
            self._append_face(face, shape_id)

    def _append_face(self, face, shape_id):
        """Add a single face to the face map"""
        h = self._get_hash(face)
        if h not in self.face_map:
            index = len(self.face_map)
            self.face_map[h] = index
            self.face_reverse_map[index] = face

    def _append_wires(self, solid, shape_id):
        """Add all wires from solid to the wire map"""
        wires = solid.wires()
        for wire in wires:
            self._append_wire(wire, shape_id)

    def _append_wire(self, wire, shape_id):
        """Add a single wire to the wire map"""
        h = self._get_hash(wire)
        if h not in self.wire_map:
            index = len(self.wire_map)
            self.wire_map[h] = index
            self.wire_reverse_map[index] = wire

    def _append_edges(self, solid, shape_id):
        """Add all edges from solid to the edge map"""
        edges = solid.edges()
        for edge in edges:
            self._append_edge(edge, shape_id)

    def _append_edge(self, edge, shape_id):
        """Add a single edge to the edge map"""
        h = self._get_hash(edge)
        if h not in self.edge_map:
            index = len(self.edge_map)
            self.edge_map[h] = index
            self.edge_reverse_map[index] = edge

    def _append_oriented_edges(self, solid, shape_id):
        """Add all oriented edges from wires to the oriented edge map"""
        wires = solid.wires()
        for wire in wires:
            oriented_edges = wire.ordered_edges()
            for oriented_edge in oriented_edges:
                self._append_oriented_edge(oriented_edge, shape_id)

    def _append_oriented_edge(self, oriented_edge, shape_id):
        """Add a single oriented edge to the oriented edge map"""
        h = self._get_hash(oriented_edge)
        is_reversed = oriented_edge.reversed()
        tup = (h, is_reversed)

        # Only add if not already present - this is normal for shared edges between faces
        if tup not in self.oriented_edge_map:
            index = len(self.oriented_edge_map)
            self.oriented_edge_map[tup] = index

    def _append_vertices(self, solid, shape_id):
        """Add all vertices from solid to the vertex map"""
        vertices = solid.vertices()
        for vertex in vertices:
            self._append_vertex(vertex, shape_id)

    def _append_vertex(self, vertex, shape_id):
        """Add a single vertex to the vertex map"""
        h = self._get_hash(vertex)
        if h not in self.vertex_map:
            index = len(self.vertex_map)
            self.vertex_map[h] = index
            self.vertex_reverse_map[index] = vertex

    def _build_connectivity(self, solid, shape_id):
        """Build connectivity information for the solid"""
        # Build vertex-edge connectivity
        vertices = list(solid.vertices())
        edges = list(solid.edges())
        faces = list(solid.faces())

        for vertex_idx, vertex in enumerate(vertices):
            vertex_id = self.vertex_index(vertex)
            connected_edges = []

            for edge_idx, edge in enumerate(edges):
                try:
                    if (edge.start_vertex().point() == vertex.point()).all() or (
                        edge.end_vertex().point() == vertex.point()
                    ).all():
                        edge_id = self.edge_index(edge)
                        connected_edges.append(edge_id)
                except Exception:
                    # Fallback comparison
                    start_point = edge.start_vertex().point()
                    end_point = edge.end_vertex().point()
                    vertex_point = vertex.point()

                    if np.allclose(start_point, vertex_point) or np.allclose(
                        end_point, vertex_point
                    ):
                        edge_id = self.edge_index(edge)
                        connected_edges.append(edge_id)

            self.vertex_edge_connectivity[shape_id][vertex_id] = connected_edges

        # Build edge-face connectivity using the mixins
        if hasattr(solid, "faces_from_edge"):
            for edge_idx, edge in enumerate(edges):
                edge_id = self.edge_index(edge)
                adjacent_faces = []

                try:
                    edge_faces = solid.faces_from_edge(edge)
                    for face in edge_faces:
                        face_id = self.face_index(face)
                        adjacent_faces.append(face_id)
                except Exception:
                    # Fallback: find faces manually
                    for face_idx, face in enumerate(faces):
                        try:
                            face_edges = list(face.edges())
                            for face_edge in face_edges:
                                if self._get_hash(face_edge) == self._get_hash(edge):
                                    face_id = self.face_index(face)
                                    if face_id not in adjacent_faces:
                                        adjacent_faces.append(face_id)
                                    break
                        except Exception:
                            pass

                self.edge_face_connectivity[shape_id][edge_id] = adjacent_faces
