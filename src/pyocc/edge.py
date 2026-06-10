"""
Edge implementation for pyocc.

This module provides the Edge class which represents a curve in 3D space.
"""
import numpy as np
import logging
from OCC.Core.TopoDS import TopoDS_Edge
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.GCPnts import GCPnts_AbscissaPoint, GCPnts_UniformAbscissa
from OCC.Core.GeomAbs import (
    GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Hyperbola,
    GeomAbs_Parabola, GeomAbs_BezierCurve, GeomAbs_BSplineCurve,
    GeomAbs_OtherCurve
)
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge

from .geometry.interval import Interval


class Edge:
    """
    An edge representing a curve in 3D space.

    This class wraps an OCC TopoDS_Edge and provides methods for
    accessing the curve properties and performing operations on edges.
    """

    @staticmethod
    def make_line_from_points(start_point, end_point):
        """
        Create a straight edge between two points.

        Args:
            start_point: Starting point as array-like [x, y, z]
            end_point: Ending point as array-like [x, y, z]

        Returns:
            Edge object representing the line
        """
        from OCC.Core.gp import gp_Pnt
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from .vertex import Vertex

        # Create OCC points
        start_pnt = gp_Pnt(float(start_point[0]), float(start_point[1]), float(start_point[2]))
        end_pnt = gp_Pnt(float(end_point[0]), float(end_point[1]), float(end_point[2]))

        # Create edge
        edge = BRepBuilderAPI_MakeEdge(start_pnt, end_pnt).Edge()

        return Edge(edge)

    @staticmethod
    def make_line_from_vertices(start_vertex, end_vertex):
        """
        Create a linear edge between two vertices.

        Args:
            start_vertex: pyocc.vertex.Vertex for start point
            end_vertex: pyocc.vertex.Vertex for end point

        Returns:
            Edge object representing a line
        """
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

        edge_maker = BRepBuilderAPI_MakeEdge(
            start_vertex.topods_vertex(),
            end_vertex.topods_vertex()
        )
        if not edge_maker.IsDone():
            return None

        return Edge(edge_maker.Edge())

    @staticmethod
    def make_circle(center, radius, direction=(0, 0, 1)):
        """
        Make a circular edge.

        Args:
            center: Center point as array-like [x, y, z]
            radius: Radius of the circle
            direction: Normal direction as array-like [x, y, z], defaults to (0, 0, 1)

        Returns:
            Edge object representing the circle
        """
        from OCC.Core.gp import gp_Circ, gp_Ax2, gp_Pnt, gp_Dir
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

        # Create center point
        center_pnt = gp_Pnt(float(center[0]), float(center[1]), float(center[2]))

        # Create direction vector (normalized)
        dir_vec = np.array(direction, dtype=float)
        dir_vec = dir_vec / np.linalg.norm(dir_vec)  # Normalize
        direction_gp = gp_Dir(float(dir_vec[0]), float(dir_vec[1]), float(dir_vec[2]))

        # Create axis
        axis = gp_Ax2(center_pnt, direction_gp)

        # Create circle
        circle = gp_Circ(axis, float(radius))

        # Create edge
        edge_maker = BRepBuilderAPI_MakeEdge(circle)
        if not edge_maker.IsDone():
            return None

        return Edge(edge_maker.Edge())

    @staticmethod
    def make_arc_of_circle(pt1, pt2, pt3):
        """
        Make an arc through three points.

        Args:
            pt1: Start point as array-like [x, y, z]
            pt2: Middle point as array-like [x, y, z]
            pt3: End point as array-like [x, y, z]

        Returns:
            Edge object representing the arc, or None if creation fails
        """
        from OCC.Core.gp import gp_Pnt
        from OCC.Core.GC import GC_MakeArcOfCircle
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

        try:
            # Create OCC points
            p1 = gp_Pnt(float(pt1[0]), float(pt1[1]), float(pt1[2]))
            p2 = gp_Pnt(float(pt2[0]), float(pt2[1]), float(pt2[2]))
            p3 = gp_Pnt(float(pt3[0]), float(pt3[1]), float(pt3[2]))

            # Create arc
            arc_maker = GC_MakeArcOfCircle(p1, p2, p3)
            if not arc_maker.IsDone():
                logging.warning("Failed to create arc: points may be collinear or invalid")
                return None

            arc = arc_maker.Value()
            edge_maker = BRepBuilderAPI_MakeEdge(arc)

            if not edge_maker.IsDone():
                logging.warning("Failed to create edge from arc")
                return None

            return Edge(edge_maker.Edge())

        except Exception as e:
            logging.error(f"Error creating arc of circle: {e}")
            return None

    def __init__(self, topods_edge):
        """
        Initialize an Edge from an OCC edge.

        Args:
            topods_edge: OCC TopoDS_Edge
        """
        if not isinstance(topods_edge, TopoDS_Edge):
            raise TypeError("Expected TopoDS_Edge")

        self._shape = topods_edge
        self._adaptor_curve = None

    def topods_edge(self):
        """
        Get the underlying OCC edge object.

        Returns:
            OCC TopoDS_Edge
        """
        # Must use proper downcasting, not constructor-based casting
        return self._shape

    def cast_to_edge(self):
        """
        Cast this shape to an Edge object.

        Returns:
            Edge object (self)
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
        Get (or create) the cached BRepAdaptor_Curve for this edge.

        Returns:
            OCC BRepAdaptor_Curve
        """
        if self._adaptor_curve is None:
            # Type cast TopoDS_Shape to TopoDS_Edge for OCC compatibility
            edge = self._shape  # type: ignore
            self._adaptor_curve = BRepAdaptor_Curve(edge)  # type: ignore
        return self._adaptor_curve

    def curve(self):
        """
        Get the underlying geometric curve.

        Returns:
            OCC Geom_Curve or None if no 3D curve is found
        """
        try:
            curve_result = BRep_Tool.Curve(self._shape)  # type: ignore
            
            # Handle different return types from BRep_Tool.Curve
            if isinstance(curve_result, tuple):
                if len(curve_result) == 3:
                    curve, first, last = curve_result
                    return curve
                elif len(curve_result) == 2:
                    curve, first = curve_result
                    # If only 2 values returned, assume last parameter is same as first
                    return curve
                else:
                    raise ValueError(f"BRep_Tool.Curve returned unexpected tuple length: {len(curve_result)}")
            else:
                # Single value returned
                return curve_result
        except Exception as e:
            raise ValueError(f"Failed to get curve from edge: {e}")

    def specific_curve(self):
        """
        Get the typed geometric curve (line, circle, spline, etc.).

        Returns:
            Typed OCC curve object (Geom_Line, Geom_Circle, etc.) or None
        """
        curve = self.curve()
        if curve is None:
            return None

        try:
            adaptor = self._get_adaptor_curve()
            curve_type = adaptor.GetType()

            if curve_type == GeomAbs_Line:
                from OCC.Core.Geom import Geom_Line
                return Geom_Line.DownCast(curve)  # type: ignore
            elif curve_type == GeomAbs_Circle:
                from OCC.Core.Geom import Geom_Circle
                return Geom_Circle.DownCast(curve)  # type: ignore
            elif curve_type == GeomAbs_Ellipse:
                from OCC.Core.Geom import Geom_Ellipse
                return Geom_Ellipse.DownCast(curve)  # type: ignore
            elif curve_type == GeomAbs_Hyperbola:
                from OCC.Core.Geom import Geom_Hyperbola
                return Geom_Hyperbola.DownCast(curve)  # type: ignore
            elif curve_type == GeomAbs_Parabola:
                from OCC.Core.Geom import Geom_Parabola
                return Geom_Parabola.DownCast(curve)  # type: ignore
            elif curve_type == GeomAbs_BezierCurve:
                from OCC.Core.Geom import Geom_BezierCurve
                return Geom_BezierCurve.DownCast(curve)  # type: ignore
            elif curve_type == GeomAbs_BSplineCurve:
                from OCC.Core.Geom import Geom_BSplineCurve
                return Geom_BSplineCurve.DownCast(curve)  # type: ignore
            else:
                # Return the generic curve for other types
                return curve

        except Exception:
            # If downcasting fails, return the generic curve
            return curve

    def has_curve(self):
        """
        Check if this edge has a 3D curve representation.

        Returns:
            True if the edge has a 3D curve
        """
        return self.curve() is not None

    def u_bounds(self):
        """
        Get the parameter range of the curve.

        Returns:
            Interval with first and last parameters
        """
        adaptor = self._get_adaptor_curve()
        first = adaptor.FirstParameter()
        last = adaptor.LastParameter()
        return Interval(first, last)

    def length(self):
        """
        Calculate the length of the edge.

        Returns:
            Length of the curve
        """
        adaptor = self._get_adaptor_curve()
        return GCPnts_AbscissaPoint.Length(adaptor)

    def point(self, u):
        """
        Get a point on the curve at the given parameter.

        Args:
            u: Curve parameter. Can be:
               - Float between 0 and 1 (normalized parameter)
               - Float in actual curve parameter range
               - If u > 1, treated as actual parameter value

        Returns:
            numpy array [x, y, z] of the point
        """
        bounds = self.u_bounds()

        # Handle parameter conversion
        if isinstance(u, (int, float)):
            if u <= 1.0 and u >= 0.0:
                # Normalized parameter [0, 1]
                param = bounds.interpolate(u)
            else:
                # Actual parameter value - clamp to bounds
                param = max(bounds.start, min(bounds.end, float(u)))  # type: ignore
        else:
            raise ValueError(f"Parameter u must be a number, got {type(u)}")

        try:
            adaptor = self._get_adaptor_curve()
            pnt = adaptor.Value(param)
            return np.array([pnt.X(), pnt.Y(), pnt.Z()])
        except Exception as e:
            raise ValueError(f"Failed to evaluate point at parameter {param}: {e}")

    def tangent(self, u):
        """
        Get the tangent vector at the given parameter.

        Args:
            u: Curve parameter, normalized between 0 and 1

        Returns:
            numpy array [dx, dy, dz] representing the tangent direction
        """
        bounds = self.u_bounds()
        param = bounds.interpolate(u)
        adaptor = self._get_adaptor_curve()

        # Get first derivative
        pnt = adaptor.Value(param)
        vec = adaptor.DN(param, 1)

        # Normalize to unit vector
        mag = np.sqrt(vec.X()**2 + vec.Y()**2 + vec.Z()**2)
        if mag > 1e-10:  # Avoid division by near-zero
            return np.array([vec.X()/mag, vec.Y()/mag, vec.Z()/mag])
        else:
            return np.array([0.0, 0.0, 0.0])

    def first_derivative(self, u):
        """
        Get the first derivative vector at the given parameter.

        Args:
            u: Curve parameter, normalized between 0 and 1

        Returns:
            numpy array [dx, dy, dz] representing the first derivative
        """
        bounds = self.u_bounds()
        param = bounds.interpolate(u)
        adaptor = self._get_adaptor_curve()

        vec = adaptor.DN(param, 1)
        return np.array([vec.X(), vec.Y(), vec.Z()])

    def closed_curve(self):
        """
        Check if the underlying curve is closed.

        Returns:
            True if the curve is closed
        """
        if not self.has_curve():
            return False

        adaptor = self._get_adaptor_curve()
        return adaptor.IsClosed()

    def closed_edge(self):
        """
        Check if this edge is closed (forms a loop).

        Returns:
            True if the edge forms a loop
        """
        # Check if the edge's endpoints are the same
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing

        # Use the curve's closedness for now
        # More robust implementation would check if start and end vertices are identical
        return self.closed_curve()

    def periodic(self):
        """
        Check if the curve is periodic.

        Returns:
            True if the curve is periodic
        """
        if not self.has_curve():
            return False

        adaptor = self._get_adaptor_curve()
        return adaptor.IsPeriodic()

    def rational(self):
        """
        Check if the curve is rational.

        Returns:
            True if the curve is rational
        """
        try:
            adaptor = self._get_adaptor_curve()
            curve_type = adaptor.GetType()

            # BSplines and Bezier curves can be rational
            if curve_type == GeomAbs_BSplineCurve:
                bspline = adaptor.BSpline()
                return bspline.IsRational()
            elif curve_type == GeomAbs_BezierCurve:
                bezier = adaptor.Bezier()
                return bezier.IsRational()

            # Conic sections are always rational (circles, ellipses, etc.)
            if curve_type in [GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Hyperbola, GeomAbs_Parabola]:
                return True

            # Other curve types (lines) are not rational
            return False

        except Exception:
            # If we can't determine rationality, assume non-rational
            return False

    def curve_type(self):
        """
        Get the type of curve as a string.

        Returns:
            String identifying the curve type
        """
        curve_type = self._get_adaptor_curve().GetType()

        type_map = {
            GeomAbs_Line: "line",
            GeomAbs_Circle: "circle",
            GeomAbs_Ellipse: "ellipse",
            GeomAbs_Hyperbola: "hyperbola",
            GeomAbs_Parabola: "parabola",
            GeomAbs_BezierCurve: "bezier",
            GeomAbs_BSplineCurve: "bspline",
            GeomAbs_OtherCurve: "other"
        }

        return type_map.get(curve_type, "unknown")

    def curve_type_enum(self):
        """
        Get the OCC curve type enum.

        Returns:
            OCC GeomAbs_CurveType enum value
        """
        return self._get_adaptor_curve().GetType()

    def get_polyline(self, points=20):
        """
        Get a polygonal approximation of the curve.

        Args:
            points: Number of points to sample

        Returns:
            numpy array of points on the curve
        """
        if not self.has_curve():
            return np.zeros((0, 3))

        adaptor = self._get_adaptor_curve()

        try:
            # Try uniform abscissa sampling first (arc length based)
            sampler = GCPnts_UniformAbscissa(adaptor, points, adaptor.FirstParameter(), adaptor.LastParameter())

            if sampler.IsDone() and sampler.NbPoints() > 0:
                # Extract the points
                pts = []
                for i in range(1, sampler.NbPoints() + 1):
                    param = sampler.Parameter(i)
                    pnt = adaptor.Value(param)
                    pts.append([pnt.X(), pnt.Y(), pnt.Z()])
                return np.array(pts)
            else:
                # Fallback to uniform parameter sampling
                logging.warning("Uniform abscissa sampling failed, using parameter sampling")
                return self._get_polyline_fallback(points)

        except Exception as e:
            logging.warning(f"Failed to get polyline with uniform abscissa: {e}")
            # Fallback to simple parameter sampling
            return self._get_polyline_fallback(points)

    def _get_polyline_fallback(self, points=20):
        """
        Fallback method for polyline generation using parameter sampling.

        Args:
            points: Number of points to sample

        Returns:
            numpy array of points on the curve
        """
        try:
            bounds = self.u_bounds()
            params = np.linspace(0.0, 1.0, points)
            pts = []

            for param in params:
                try:
                    pt = self.point(param)  # This uses normalized parameters
                    pts.append(pt)
                except Exception:
                    continue

            return np.array(pts) if pts else np.zeros((0, 3))

        except Exception as e:
            logging.error(f"Fallback polyline generation failed: {e}")
            return np.zeros((0, 3))

    def find_closest_point_data(self, datum):
        """
        Find closest point on edge to a given 3D point.

        Args:
            datum: Point to find closest point to (numpy array or list)

        Returns:
            Dict with keys: 'point', 'parameter', 'distance', 'shape'
        """
        if not self.has_curve():
            return {
                'point': np.array(datum),
                'parameter': 0.0,
                'distance': 0.0,
                'shape': self
            }

        try:
            # Use OCC's extrema calculation
            from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
            from OCC.Core.gp import gp_Pnt

            # Convert datum to OCC point
            if isinstance(datum, np.ndarray):
                datum_pnt = gp_Pnt(float(datum[0]), float(datum[1]), float(datum[2]))
            else:
                datum_pnt = gp_Pnt(float(datum[0]), float(datum[1]), float(datum[2]))

            # Get the 3D curve and its parameter range
            curve, first, last = BRep_Tool.Curve(self.topods_edge())  # type: ignore

            if curve is None:
                raise ValueError("No 3D curve found")

            # Project point onto curve
            projector = GeomAPI_ProjectPointOnCurve(datum_pnt, curve, first, last)

            if projector.NbPoints() > 0:
                # Get closest point
                closest_pnt = projector.NearestPoint()
                closest_param = projector.LowerDistanceParameter()
                distance = projector.LowerDistance()

                # Convert to normalized parameter
                bounds = self.u_bounds()
                norm_param = bounds.normalize(closest_param)

                return {
                    'point': np.array([closest_pnt.X(), closest_pnt.Y(), closest_pnt.Z()]),
                    'parameter': norm_param,
                    'distance': distance,
                    'shape': self
                }
            else:
                # Projection failed, use fallback method
                return self._find_closest_point_fallback(datum)

        except Exception as e:
            logging.warning(f"Error in closest point projection: {e}, using fallback")
            return self._find_closest_point_fallback(datum)

    def _find_closest_point_fallback(self, datum):
        """
        Fallback method for finding closest point using polyline sampling.

        Args:
            datum: Point to find closest point to

        Returns:
            Dict with closest point data
        """
        try:
            # Sample the curve and find closest point
            pts = self.get_polyline(50)
            if len(pts) == 0:
                return {
                    'point': np.array(datum),
                    'parameter': 0.0,
                    'distance': 0.0,
                    'shape': self
                }

            # Find closest sampled point
            datum_array = np.array(datum)
            diffs = pts - datum_array
            distances = np.linalg.norm(diffs, axis=1)
            idx = np.argmin(distances)

            # Approximate parameter based on index
            norm_param = idx / (len(pts) - 1) if len(pts) > 1 else 0.0

            return {
                'point': pts[idx],
                'parameter': norm_param,
                'distance': distances[idx],
                'shape': self
            }

        except Exception as e:
            logging.error(f"Fallback closest point failed: {e}")
            return {
                'point': np.array(datum),
                'parameter': 0.0,
                'distance': 0.0,
                'shape': self
            }

    def start_vertex(self):
        """
        Returns the starting vertex of the edge while considering the edge orientation.

        Returns:
            pyocc.vertex.Vertex: Start vertex
        """
        # Import inside method to avoid circular imports
        from .vertex import Vertex
        return Vertex(ShapeAnalysis_Edge().FirstVertex(self.topods_shape()))  # type: ignore

    def end_vertex(self):
        """
        Returns the ending vertex of the edge while considering the edge orientation.

        Returns:
            pyocc.vertex.Vertex: End vertex
        """
        # Import inside method to avoid circular imports
        from .vertex import Vertex
        return Vertex(ShapeAnalysis_Edge().LastVertex(self.topods_shape()))  # type: ignore

    def __str__(self):
        """String representation of edge."""
        try:
            # Get basic properties
            has_curve = self.has_curve()
            if not has_curve:
                return "Edge(no_curve)"

            curve_type = self.curve_type()
            length = self.length()
            closed = "closed" if self.closed_curve() else "open"

            # Get parameter bounds
            bounds = self.u_bounds()

            # Check if periodic or rational
            extra_info = []
            if self.periodic():
                extra_info.append("periodic")
            if self.rational():
                extra_info.append("rational")

            # Build string
            info_str = f"Edge({curve_type}, length={length:.3f}, {closed}"
            if extra_info:
                info_str += f", {', '.join(extra_info)}"
            info_str += f", param=[{bounds.start:.3f}, {bounds.end:.3f}])"  # type: ignore

            return info_str

        except Exception as e:
            return f"Edge(error: {e})"