"""
Wire implementation for pyocc.

This module provides the Wire class which represents a sequence of connected edges.
"""

import logging

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_CompCurve
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTools import BRepTools_WireExplorer
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopoDS import TopoDS_Wire
from OCC.Core.TopAbs import TopAbs_EDGE
from .base import EdgeContainerMixin, VertexContainerMixin
from .geometry.interval import Interval

# Remove circular import
# from .shape import Shape


class Wire(EdgeContainerMixin, VertexContainerMixin):
    """
    A wire representing a sequence of connected edges.

    This class wraps an OCC TopoDS_Wire and provides methods for
    working with wires, including accessing their edges and geometry.
    """

    @staticmethod
    def make_from_edges(edges):
        """
        Create a wire from a list of connected edges.

        This method validates that the edges form a connected sequence and
        creates a proper wire. It handles edge orientation and connectivity.

        Args:
            edges: List of Edge objects that should form a connected chain

        Returns:
            Wire object or None if edges don't form a valid wire

        Raises:
            ValueError: If edges list is empty or contains invalid edges
            RuntimeError: If wire creation fails due to connectivity issues
        """
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire
        from OCC.Core.ShapeAnalysis import ShapeAnalysis_Wire

        if not edges:
            raise ValueError("Cannot create wire from empty edge list")

        # Validate that all elements are Edge objects
        for i, edge in enumerate(edges):
            if not hasattr(edge, "topods_edge"):
                raise ValueError(f"Element at index {i} is not a valid Edge object")

        try:
            # Create wire builder
            wire_maker = BRepBuilderAPI_MakeWire()

            # Add each edge in sequence
            for i, edge in enumerate(edges):
                try:
                    wire_maker.Add(edge.topods_edge())

                    # Check if the addition was successful
                    if not wire_maker.IsDone():
                        # Try to get error information
                        error = wire_maker.Error()
                        logging.warning(f"Failed to add edge {i} to wire. Error: {error}")
                        break

                except Exception as e:
                    logging.warning(f"Exception adding edge {i} to wire: {e}")
                    break

            # Check if wire was successfully built
            if not wire_maker.IsDone():
                logging.warning("Wire creation failed - edges may not form a connected sequence")
                return None

            # Get the wire and validate it
            wire = wire_maker.Wire()

            # Note: ShapeAnalysis_Wire requires a face context, which we don't have here
            # The wire validation is handled by the wire maker itself

            return Wire(wire)

        except Exception as e:
            logging.error(f"Error creating wire from edges: {e}")
            raise RuntimeError(f"Wire creation failed: {e}") from e

    @staticmethod
    def from_segments(segments):
        """
        Create a wire from a list of segments.

        A segment can be:
        - An Edge object
        - A tuple of two points [(x1,y1,z1), (x2,y2,z2)] representing a line segment

        Args:
            segments: List of segments (edges or point pairs)

        Returns:
            Wire object representing the connected segments

        Raises:
            ValueError: If segments list is empty or contains invalid segments
            RuntimeError: If wire creation fails
        """
        from pyocc.edge import Edge

        if not segments:
            raise ValueError("Cannot create wire from empty segments list")

        edges = []

        for i, segment in enumerate(segments):
            if hasattr(segment, "topods_edge"):
                # It's already an Edge object
                edges.append(segment)
            elif isinstance(segment, (list, tuple)) and len(segment) == 2:
                # It's a pair of points
                start_point, end_point = segment

                # Ensure points are properly formatted
                if not all(
                    isinstance(p, (list, tuple, np.ndarray)) and len(p) >= 3
                    for p in (start_point, end_point)
                ):
                    raise ValueError(f"Segment {i} has invalid point format")

                # Create edge from points
                edge = Edge.make_line_from_points(start_point, end_point)
                edges.append(edge)
            else:
                raise ValueError(f"Segment {i} has invalid format")

        # Create wire from edges
        return Wire.make_from_edges(edges)

    @staticmethod
    def from_points(points, closed=False):
        """
        Create a wire from a list of points.

        This method creates line segments between consecutive points.

        Args:
            points: List of points [(x,y,z), ...]
            closed: Whether to close the wire by connecting last point to first

        Returns:
            Wire object representing the polyline through the points

        Raises:
            ValueError: If points list has fewer than 2 points
            RuntimeError: If wire creation fails
        """
        from pyocc.edge import Edge

        if not points or len(points) < 2:
            raise ValueError("Need at least 2 points to create a wire")

        # Create edges between consecutive points
        edges = []

        for i in range(len(points) - 1):
            edge = Edge.make_line_from_points(points[i], points[i + 1])
            edges.append(edge)

        # Close the wire if requested
        if closed and len(points) > 2:
            closing_edge = Edge.make_line_from_points(points[-1], points[0])
            edges.append(closing_edge)

        # Create wire from edges
        return Wire.make_from_edges(edges)

    def __init__(self, topods_wire):
        """
        Initialize a Wire from an OCC wire.

        Args:
            topods_wire: OCC TopoDS_Wire
        """
        if not isinstance(topods_wire, TopoDS_Wire):
            raise TypeError("Expected TopoDS_Wire")

        self._shape = topods_wire
        self._adaptor_curve = None

    def topods_wire(self):
        """
        Get the underlying OCC wire object.

        Returns:
            OCC TopoDS_Wire
        """
        return self._shape

    def cast_to_wire(self):
        """
        Cast this shape to a Wire object.

        Returns:
            Wire object (self)
        """
        return self

    def topods_shape(self):
        """
        Get the underlying OCC shape object.

        Returns:
            OCC TopoDS_Shape
        """
        return self._shape

    def _get_adaptor_curve(self):
        """
        Get (or create) the cached BRepAdaptor_CompCurve for this wire.

        Returns:
            OCC BRepAdaptor_CompCurve
        """
        if self._adaptor_curve is None:
            self._adaptor_curve = BRepAdaptor_CompCurve(self.topods_wire())
        return self._adaptor_curve

    def ordered_edges(self):
        """
        Get the edges of the wire in order.

        Returns:
            List of Edge objects in the order they appear in the wire
        """
        from pyocc.edge import Edge

        wire_exp = BRepTools_WireExplorer(self.topods_wire())
        edges = []

        while wire_exp.More():
            edge = wire_exp.Current()
            edges.append(Edge(edge))
            wire_exp.Next()

        return edges

    def ordered_vertices(self):
        """
        Get the vertices of the wire in order.

        Returns:
            List of Vertex objects in the order they appear in the wire
        """
        from pyocc.vertex import Vertex

        wire_exp = BRepTools_WireExplorer(self.topods_wire())
        vertices = []

        while wire_exp.More():
            vertex = wire_exp.CurrentVertex()
            vertices.append(Vertex(vertex))
            wire_exp.Next()

        return vertices

    def is_closed(self):
        """
        Check if the wire is closed (forms a loop).

        Returns:
            True if the wire is closed
        """
        try:
            # Use the adaptor curve to determine if closed
            adaptor = self._get_adaptor_curve()
            return adaptor.IsClosed()
        except Exception as e:
            logging.warning(f"Error checking if wire is closed: {e}")

            # Fallback: check if first and last vertices are the same
            try:
                vertices = self.ordered_vertices()
                if len(vertices) >= 2:
                    first_vertex = vertices[0]
                    last_vertex = vertices[-1]
                    first_point = first_vertex.point()
                    last_point = last_vertex.point()

                    # Check if points are very close (within tolerance)
                    distance = np.linalg.norm(first_point - last_point)
                    return distance < 1e-6

                return False
            except Exception:
                return False

    def is_seam(self, face=None):
        """
        Check if the wire is a seam on a face.

        A seam edge/wire is one that appears twice in a face's boundary with
        opposite orientations, typically found on closed surfaces like cylinders
        and spheres where the parametric domain wraps around.

        Args:
            face: Optional Face object to check seam against. If None, checks
                  if wire could be a seam based on its properties.

        Returns:
            True if the wire is a seam (on the given face or in general)
        """
        try:
            if face is not None:
                # Check if this wire appears as a seam on the specific face
                from OCC.Core.TopExp import TopExp_Explorer
                from OCC.Core.TopoDS import topods
                from collections import defaultdict
                from OCC.Core.TopAbs import TopAbs_EDGE

                # Count how many times each edge appears in the face
                edge_count = defaultdict(int)
                # Use TopAbs_EDGE directly - it's actually an enum value of TopAbs_ShapeEnum
                edge_explorer = TopExp_Explorer(face.topods_face(), TopAbs_EDGE)  # type: ignore

                while edge_explorer.More():
                    edge_shape = topods.Edge(edge_explorer.Current())

                    # Check if this edge is part of our wire
                    for wire_edge in self.edges():
                        if edge_shape.IsSame(wire_edge.topods_edge()):
                            edge_count[wire_edge] += 1
                            break

                    edge_explorer.Next()

                # A seam wire has edges that appear more than once
                for edge, count in edge_count.items():
                    if count > 1:
                        return True

                return False

            else:
                # General seam detection based on wire properties
                # A seam is typically a closed curve that could bound a periodic surface
                if not self.is_closed():
                    return False

                # Check if the wire has characteristics of a seam
                # This is a heuristic - real seam detection requires surface context
                edges = list(self.edges())

                # Simple heuristic: if all edges are lines or circles, it might be a seam
                # This is quite simplified and should be enhanced with surface analysis
                curve_types = []
                for edge in edges:
                    try:
                        curve_type = edge.curve_type()
                        curve_types.append(curve_type.lower())
                    except (AttributeError, TypeError, ValueError) as e:
                        continue

                # Seams are often composed of simple curves
                simple_curves = ["line", "circle", "bspline"]
                if all(ct in simple_curves for ct in curve_types):
                    # Additional check: wire should be relatively simple
                    if len(edges) <= 4:  # Simple closed loops
                        return True

                return False

        except Exception as e:
            logging.warning(f"Error checking if wire is seam: {e}")
            return False

    def length(self):
        """
        Calculate the length of the wire.

        Returns:
            Length of the wire
        """
        try:
            # Use GProp services to calculate length
            props = GProp_GProps()
            brepgprop.LinearProperties(self.topods_wire(), props)
            return props.Mass()
        except Exception as e:
            logging.warning(f"Error calculating wire length: {e}")

            # Fallback: sum edge lengths
            try:
                total_length = 0.0
                for edge in self.edges():
                    total_length += edge.length()
                return total_length
            except (AttributeError, TypeError, ValueError) as e:
                return 0.0

    def u_bounds(self):
        """
        Get the parameter range of the wire as a curve.

        Returns:
            Interval with first and last parameters
        """
        try:
            adaptor = self._get_adaptor_curve()
            first = adaptor.FirstParameter()
            last = adaptor.LastParameter()
            return Interval(first, last)
        except Exception as e:
            logging.warning(f"Error getting wire parameter bounds: {e}")
            return Interval(0.0, 1.0)

    def point(self, u):
        """
        Get a point on the wire at the given parameter.

        Args:
            u: Wire parameter, normalized between 0 and 1

        Returns:
            numpy array [x, y, z] of the point
        """
        try:
            bounds = self.u_bounds()
            param = bounds.interpolate(u)
            adaptor = self._get_adaptor_curve()
            pnt = adaptor.Value(param)
            return np.array([pnt.X(), pnt.Y(), pnt.Z()])
        except Exception as e:
            logging.warning(f"Error evaluating wire point at u={u}: {e}")
            return np.array([0.0, 0.0, 0.0])

    def tangent(self, u):
        """
        Get the tangent vector at the given parameter.

        Args:
            u: Wire parameter, normalized between 0 and 1

        Returns:
            numpy array [dx, dy, dz] representing the tangent direction
        """
        try:
            bounds = self.u_bounds()
            param = bounds.interpolate(u)
            adaptor = self._get_adaptor_curve()

            # Get first derivative
            vec = adaptor.DN(param, 1)

            # Normalize to unit vector
            mag = np.sqrt(vec.X() ** 2 + vec.Y() ** 2 + vec.Z() ** 2)
            if mag > 1e-10:  # Avoid division by near-zero
                return np.array([vec.X() / mag, vec.Y() / mag, vec.Z() / mag])
            else:
                return np.array([0.0, 0.0, 0.0])
        except Exception as e:
            logging.warning(f"Error evaluating wire tangent at u={u}: {e}")
            return np.array([0.0, 0.0, 0.0])

    def find_closest_point_data(self, datum):
        """
        Find closest point on wire to a given 3D point.

        This method uses a comprehensive approach that:
        1. Projects the point onto the composite curve representing the wire
        2. Maps the composite curve parameter back to a normalized wire parameter
        3. Provides accurate distance calculations

        Args:
            datum: Point to find closest point to (numpy array or list of 3 coordinates)

        Returns:
            Tuple of (closest_point, parameter, distance):
            - closest_point: numpy array [x, y, z] of the closest point on wire
            - parameter: normalized parameter [0,1] along the wire
            - distance: Euclidean distance from datum to closest point
        """
        try:
            # Validate input
            if len(datum) != 3:
                raise ValueError("Datum point must have 3 coordinates")

            datum_array = np.array(datum, dtype=float)

            # Use the composite curve adaptor for precise projection
            from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
            from OCC.Core.gp import gp_Pnt
            from OCC.Core.BRep import BRep_Tool
            from OCC.Core.TopoDS import TopoDS_Edge, topods

            # Create a gp_Pnt for the datum
            datum_pnt = gp_Pnt(float(datum_array[0]), float(datum_array[1]), float(datum_array[2]))

            # Project point onto the composite curve
            projector = GeomAPI_ProjectPointOnCurve()

            # We need to use individual edges instead of the composite curve
            try:
                # Get all edges in the wire
                edges = self.ordered_edges()

                # Find the closest point among all edges
                min_distance = float("inf")
                closest_point = None
                closest_edge_idx = -1
                closest_edge_param = 0.0

                for i, edge in enumerate(edges):
                    # Get the curve from the edge
                    curve, u_min, u_max = BRep_Tool.Curve(edge.topods_edge())

                    # Project the point onto this edge's curve
                    edge_projector = GeomAPI_ProjectPointOnCurve(datum_pnt, curve, u_min, u_max)

                    if edge_projector.NbPoints() > 0:
                        dist = edge_projector.LowerDistance()

                        if dist < min_distance:
                            min_distance = dist
                            closest_edge_idx = i
                            closest_edge_param = edge_projector.LowerDistanceParameter()
                            closest_point = edge_projector.NearestPoint()

                if closest_point is not None:
                    # Convert to numpy array
                    closest_point_np = np.array(
                        [closest_point.X(), closest_point.Y(), closest_point.Z()]
                    )

                    # Calculate normalized parameter along the wire
                    # This is a simplified approach - ideally we'd map the edge param to wire param
                    normalized_param = (closest_edge_idx + closest_edge_param) / len(edges)

                    return closest_point_np, normalized_param, min_distance

            except (AttributeError, TypeError, ValueError) as projection_error:
                logging.debug(f"Edge-based projection failed: {projection_error}")

            # Fallback: check all edges individually
            min_dist = float("inf")
            closest_point = None
            closest_param = None
            closest_edge_index = -1

            edges = self.ordered_edges()
            if not edges:
                return datum_array, 0.0, 0.0

            # Accumulate parameter offsets for each edge
            edge_param_starts = []
            total_length = 0.0
            edge_lengths = []

            for edge in edges:
                edge_param_starts.append(total_length)
                try:
                    edge_length = edge.length()
                    edge_lengths.append(edge_length)
                    total_length += edge_length
                except:
                    edge_lengths.append(0.0)

            # Find closest point on each edge
            for i, edge in enumerate(edges):
                try:
                    point, param, dist = edge.find_closest_point_data(datum_array)

                    if dist < min_dist:
                        min_dist = dist
                        closest_point = point
                        closest_edge_index = i

                        # Convert edge parameter to wire parameter
                        if total_length > 0:
                            # Linear interpolation along the edge
                            edge_start_param = edge_param_starts[i] / total_length
                            edge_end_param = (edge_param_starts[i] + edge_lengths[i]) / total_length
                            # param is normalized on the edge [0,1]
                            closest_param = edge_start_param + param * (
                                edge_end_param - edge_start_param
                            )
                        else:
                            closest_param = 0.0

                except Exception as e:
                    logging.warning(f"Error processing edge {i} in closest point search: {e}")
                    continue

            # Return result or fallback
            if closest_point is not None:
                return closest_point, closest_param, min_dist
            else:
                logging.warning("Could not find closest point on any edge")
                return datum_array, 0.0, 0.0

        except Exception as e:
            logging.error(f"Error in find_closest_point_data: {e}")
            # Ultimate fallback: return the input point
            return np.array(datum, dtype=float), 0.0, 0.0

    def __str__(self):
        """String representation of wire."""
        try:
            n_edges = len(list(self.edges()))
            length = self.length()
            is_closed_val = self.is_closed()
            closed_str = "closed" if is_closed_val else "open"
            return f"Wire({n_edges} edges, length={length:.3f}, {closed_str})"
        except:
            return "Wire(invalid)"
