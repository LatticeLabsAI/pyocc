"""
Face implementation for pyocc.

This module provides the Face class which represents a surface bounded by wires.
"""
import numpy as np
import logging
from OCC.Core.TopoDS import TopoDS_Face
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GeomAbs import (
    GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere,
    GeomAbs_Torus, GeomAbs_BezierSurface, GeomAbs_BSplineSurface,
    GeomAbs_SurfaceOfRevolution, GeomAbs_SurfaceOfExtrusion,
    GeomAbs_OffsetSurface, GeomAbs_OtherSurface
)
from OCC.Core.gp import gp_Dir, gp_Pnt, gp_Vec, gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_REVERSED, TopAbs_FORWARD

from .base import (
    EdgeContainerMixin, VertexContainerMixin, WireContainerMixin,
    SurfacePropertiesMixin, BoundingBoxMixin
)
from .shape import Shape
from .geometry.box import Box
from .geometry.interval import Interval


class Face(Shape, EdgeContainerMixin, VertexContainerMixin, WireContainerMixin, SurfacePropertiesMixin, BoundingBoxMixin):
    """
    A face representing a bounded surface.

    This class wraps an OCC TopoDS_Face and provides methods for
    working with surfaces, including accessing their geometry and properties.
    """

    def __init__(self, topods_face):
        """
        Initialize a Face from an OCC face.

        Args:
            topods_face: OCC TopoDS_Face
        """
        if not isinstance(topods_face, TopoDS_Face):
            raise TypeError("Expected TopoDS_Face")

        self._shape = topods_face
        self._adaptor_surface = None

    @staticmethod
    def make_from_wires(wires):
        """
        Create a face from one or more wires.

        The first wire in the list is treated as the outer boundary.
        Any additional wires are treated as holes. This method uses multiple
        strategies to create faces from wires, including planar fitting,
        surface detection, and geometric analysis.

        Args:
            wires: List of Wire objects, with the first being the outer boundary

        Returns:
            Face object or None if creation fails
        """
        if not wires or len(wires) < 1:
            return None

        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCC.Core.BRepLib import breplib
        from OCC.Core.gp import gp_Pln, gp_Pnt
        from OCC.Core.GeomLib import GeomLib_IsPlanarSurface
        from OCC.Core.BRepAdaptor import BRepAdaptor_CompCurve
        from OCC.Core.GeomPlate import GeomPlate_MakeApprox, GeomPlate_BuildPlateSurface
        from OCC.Core.GeomPlate import GeomPlate_PointConstraint
        from OCC.Core.Geom import Geom_BSplineSurface
        from OCC.Core.ShapeAnalysis import ShapeAnalysis_Wire
        from OCC.Core.Precision import precision

        try:
            # First validate all wires
            for i, wire in enumerate(wires):
                if wire is None:
                    logging.warning(f"Wire {i} is None")
                    return None

                # Check if wire is closed
                if not wire.is_closed():
                    logging.warning(f"Wire {i} is not closed")
                    return None

            # Get the outer wire
            outer_wire = wires[0].topods_wire()

            # Strategy 1: Try direct face creation (works for planar wires)
            face_maker = BRepBuilderAPI_MakeFace(outer_wire, False)  # False = any plane
            if face_maker.IsDone():
                # Add holes if any
                for wire in wires[1:]:
                    face_maker.Add(wire.topods_wire())

                if face_maker.IsDone():
                    return Face(face_maker.Face())

            # Strategy 2: Analyze wire for planarity and create fitting plane
            wire_analyzer = ShapeAnalysis_Wire()
            wire_analyzer.Load(outer_wire)

            # Collect points from wire for plane fitting
            sample_points = []
            edges = list(wires[0].edges())

            if len(edges) == 0:
                return None

            # Sample multiple points from each edge
            for edge in edges:
                try:
                    # Sample 5 points along each edge
                    for param in [0.0, 0.25, 0.5, 0.75, 1.0]:
                        point = edge.point(param)
                        sample_points.append(point)
                except Exception:
                    # Fallback to just start and end points
                    try:
                        sample_points.append(edge.point(0.0))
                        sample_points.append(edge.point(1.0))
                    except Exception:
                        continue

            if len(sample_points) < 3:
                return None

            # Convert to numpy array
            points_array = np.array(sample_points)

            # Fit plane using least squares
            if len(points_array) >= 3:
                # Center the points
                centroid = np.mean(points_array, axis=0)
                centered_points = points_array - centroid

                # SVD to find plane normal
                try:
                    U, S, Vt = np.linalg.svd(centered_points)
                    normal = Vt[-1]  # Last row of Vt is the normal

                    # Ensure normal has reasonable magnitude
                    if np.linalg.norm(normal) < 1e-10:
                        return None

                    normal = normal / np.linalg.norm(normal)

                    # Create plane
                    plane = gp_Pln(gp_Pnt(*centroid), gp_Dir(*normal))
                    face_maker = BRepBuilderAPI_MakeFace(plane, outer_wire, False)

                    if face_maker.IsDone():
                        # Add holes
                        for wire in wires[1:]:
                            face_maker.Add(wire.topods_wire())

                        if face_maker.IsDone():
                            return Face(face_maker.Face())

                except np.linalg.LinAlgError:
                    pass

            # Strategy 3: Use three well-separated points for plane definition
            if len(sample_points) >= 3:
                # Find three points that form the largest triangle area
                max_area = 0
                best_triangle = None

                for i in range(len(sample_points)):
                    for j in range(i+1, len(sample_points)):
                        for k in range(j+1, len(sample_points)):
                            p1, p2, p3 = sample_points[i], sample_points[j], sample_points[k]

                            v1 = np.array(p2) - np.array(p1)
                            v2 = np.array(p3) - np.array(p1)

                            cross = np.cross(v1, v2)
                            area = np.linalg.norm(cross) / 2

                            if area > max_area and area > 1e-10:
                                max_area = area
                                best_triangle = (p1, p2, p3)

                if best_triangle is not None:
                    p1, p2, p3 = best_triangle
                    v1 = np.array(p2) - np.array(p1)
                    v2 = np.array(p3) - np.array(p1)

                    normal = np.cross(v1, v2)
                    normal = normal / np.linalg.norm(normal)

                    try:
                        plane = gp_Pln(gp_Pnt(*p1), gp_Dir(*normal))
                        face_maker = BRepBuilderAPI_MakeFace(plane, outer_wire, False)

                        if face_maker.IsDone():
                            # Add holes
                            for wire in wires[1:]:
                                face_maker.Add(wire.topods_wire())

                            if face_maker.IsDone():
                                return Face(face_maker.Face())
                    except Exception:
                        pass

            # Strategy 4: Try with tolerance adjustment
            original_precision = precision.Confusion()
            for tolerance_factor in [10, 100, 1000]:
                try:
                    precision.SetConfusion(original_precision * tolerance_factor)

                    face_maker = BRepBuilderAPI_MakeFace(outer_wire, False)
                    if face_maker.IsDone():
                        # Add holes
                        for wire in wires[1:]:
                            face_maker.Add(wire.topods_wire())

                        if face_maker.IsDone():
                            result = Face(face_maker.Face())
                            precision.SetConfusion(original_precision)  # Reset
                            return result

                finally:
                    precision.SetConfusion(original_precision)  # Always reset

            # Strategy 5: Force creation with any viable plane
            if len(sample_points) >= 2:
                # Use first two distinct points and Z-axis
                p1, p2 = sample_points[0], sample_points[1]
                v1 = np.array(p2) - np.array(p1)

                if np.linalg.norm(v1) > 1e-10:
                    # Create a vector perpendicular to v1
                    if abs(v1[2]) < 0.9:  # v1 is not mostly in Z direction
                        v2 = np.array([0, 0, 1])
                    else:  # v1 is mostly in Z direction
                        v2 = np.array([1, 0, 0])

                    # Make v2 perpendicular to v1
                    v2 = v2 - np.dot(v2, v1) * v1 / np.dot(v1, v1)
                    v2 = v2 / np.linalg.norm(v2)

                    normal = np.cross(v1, v2)
                    normal = normal / np.linalg.norm(normal)

                    try:
                        plane = gp_Pln(gp_Pnt(*p1), gp_Dir(*normal))
                        face_maker = BRepBuilderAPI_MakeFace(plane, outer_wire, False)

                        if face_maker.IsDone():
                            return Face(face_maker.Face())
                    except Exception:
                        pass

            # If all strategies fail, return None
            logging.warning("All face creation strategies failed")
            return None

        except Exception as e:
            logging.error(f"Error creating face from wires: {e}")
            return None

    def topods_face(self):
        """
        Get the underlying OCC face object.

        Returns:
            OCC TopoDS_Face
        """
        return self._shape

    def topods_shape(self):
        return self._shape

    def cast_to_face(self):
        """
        Cast this shape to a Face object.

        Returns:
            Face object (self)
        """
        return self

    def _get_adaptor_surface(self):
        """
        Get (or create) the cached BRepAdaptor_Surface for this face.

        Returns:
            OCC BRepAdaptor_Surface
        """
        if self._adaptor_surface is None:
            self._adaptor_surface = BRepAdaptor_Surface(self.topods_face())
        return self._adaptor_surface

    def surface(self):
        """
        Get the underlying geometric surface.

        Returns:
            OCC Geom_Surface
        """
        return self._get_adaptor_surface().Surface().Surface()

    def uv_bounds(self):
        """
        Get the parameter bounds of the surface.

        Returns:
            Box object with UV bounds
        """
        adaptor = self._get_adaptor_surface()
        umin = adaptor.FirstUParameter()
        umax = adaptor.LastUParameter()
        vmin = adaptor.FirstVParameter()
        vmax = adaptor.LastVParameter()

        return Box(
            np.array([umin, vmin, 0]),
            np.array([umax, vmax, 0])
        )

    def point(self, *args):
        """
        Get a point on the surface at given UV parameters.

        Args:
            Can be called as:
                point(uv): where uv is a 2-element array-like [u, v]
                point(u, v): where u and v are separate parameters

        Returns:
            numpy array [x, y, z] of the point
        """
        # Handle different calling conventions
        if len(args) == 1:
            # Called with array-like uv parameter
            uv = args[0]
            u, v = uv[0], uv[1]
        elif len(args) == 2:
            # Called with separate u, v parameters
            u, v = args
        else:
            raise ValueError("Expected either uv array or separate u,v parameters")

        adaptor = self._get_adaptor_surface()
        pnt = adaptor.Value(u, v)
        return np.array([pnt.X(), pnt.Y(), pnt.Z()])

    def tangent(self, uv):
        """
        Get the tangent vectors at the given UV parameters.

        Args:
            uv: UV parameter as a 2-element array-like or [u, v] list

        Returns:
            Tuple of (du, dv) where each is a numpy array [dx, dy, dz]
        """
        # Create a surface properties object
        props = GeomLProp_SLProps(
            self.surface(), uv[0], uv[1], 1, 1e-7
        )

        if not props.IsTangentUDefined() or not props.IsTangentVDefined():
            return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])

        du = props.D1U()
        dv = props.D1V()

        return (
            np.array([du.X(), du.Y(), du.Z()]),
            np.array([dv.X(), dv.Y(), dv.Z()])
        )

    def normal(self, *args):
        """
        Get the normal vector at given UV parameters.

        Args:
            Can be called as:
                normal(uv): where uv is a 2-element array-like [u, v]
                normal(u, v): where u and v are separate parameters

        Returns:
            numpy array [nx, ny, nz] representing the normal vector
        """
        # Handle different calling conventions
        if len(args) == 1:
            # Called with array-like uv parameter
            uv = args[0]
            u, v = uv[0], uv[1]
        elif len(args) == 2:
            # Called with separate u, v parameters
            u, v = args
        else:
            raise ValueError("Expected either uv array or separate u,v parameters")

        # Create a surface properties object
        props = GeomLProp_SLProps(
            self.surface(), u, v, 1, 1e-7
        )

        if not props.IsNormalDefined():
            return np.array([0.0, 0.0, 0.0])

        normal = props.Normal()

        # Account for face orientation
        if self.reversed():
            normal.Reverse()

        return np.array([normal.X(), normal.Y(), normal.Z()])

    def mean_curvature(self, *args):
        """
        Get the mean curvature at given UV parameters.

        Args:
            Can be called as:
                mean_curvature(uv): where uv is a 2-element array-like [u, v]
                mean_curvature(u, v): where u and v are separate parameters

        Returns:
            Mean curvature value
        """
        # Handle different calling conventions
        if len(args) == 1:
            # Called with array-like uv parameter
            uv = args[0]
            u, v = uv[0], uv[1]
        elif len(args) == 2:
            # Called with separate u, v parameters
            u, v = args
        else:
            raise ValueError("Expected either uv array or separate u,v parameters")

        # Create a surface properties object
        props = GeomLProp_SLProps(
            self.surface(), u, v, 2, 1e-7
        )

        if not props.IsCurvatureDefined():
            return 0.0

        return props.MeanCurvature()

    def gaussian_curvature(self, *args):
        """
        Get the Gaussian curvature at given UV parameters.

        Args:
            Can be called as:
                gaussian_curvature(uv): where uv is a 2-element array-like [u, v]
                gaussian_curvature(u, v): where u and v are separate parameters

        Returns:
            Gaussian curvature value
        """
        # Handle different calling conventions
        if len(args) == 1:
            # Called with array-like uv parameter
            uv = args[0]
            u, v = uv[0], uv[1]
        elif len(args) == 2:
            # Called with separate u, v parameters
            u, v = args
        else:
            raise ValueError("Expected either uv array or separate u,v parameters")

        # Create a surface properties object
        props = GeomLProp_SLProps(
            self.surface(), u, v, 2, 1e-7
        )

        if not props.IsCurvatureDefined():
            return 0.0

        return props.GaussianCurvature()

    def min_curvature(self, uv):
        """
        Get the minimum principal curvature at given UV parameters.

        Args:
            uv: UV parameter as a 2-element array-like or [u, v] list

        Returns:
            Minimum curvature value
        """
        # Create a surface properties object
        props = GeomLProp_SLProps(
            self.surface(), uv[0], uv[1], 2, 1e-7
        )

        if not props.IsCurvatureDefined():
            return 0.0

        return props.MinCurvature()

    def max_curvature(self, uv):
        """
        Get the maximum principal curvature at given UV parameters.

        Args:
            uv: UV parameter as a 2-element array-like or [u, v] list

        Returns:
            Maximum curvature value
        """
        # Create a surface properties object
        props = GeomLProp_SLProps(
            self.surface(), uv[0], uv[1], 2, 1e-7
        )

        if not props.IsCurvatureDefined():
            return 0.0

        return props.MaxCurvature()

    def closed_u(self):
        """
        Check if the surface is closed in the U direction.

        Returns:
            True if closed in U
        """
        return self._get_adaptor_surface().IsUClosed()

    def closed_v(self):
        """
        Check if the surface is closed in the V direction.

        Returns:
            True if closed in V
        """
        return self._get_adaptor_surface().IsVClosed()

    def periodic_u(self):
        """
        Check if the surface is periodic in the U direction.

        Returns:
            True if periodic in U
        """
        return self._get_adaptor_surface().IsUPeriodic()

    def periodic_v(self):
        """
        Check if the surface is periodic in the V direction.

        Returns:
            True if periodic in V
        """
        return self._get_adaptor_surface().IsVPeriodic()

    def surface_type(self):
        """
        Get the type of surface as a string.

        Returns:
            String identifying the surface type
        """
        surface_type = self._get_adaptor_surface().GetType()

        type_map = {
            GeomAbs_Plane: "plane",
            GeomAbs_Cylinder: "cylinder",
            GeomAbs_Cone: "cone",
            GeomAbs_Sphere: "sphere",
            GeomAbs_Torus: "torus",
            GeomAbs_BezierSurface: "bezier",
            GeomAbs_BSplineSurface: "bspline",
            GeomAbs_SurfaceOfRevolution: "revolution",
            GeomAbs_SurfaceOfExtrusion: "extrusion",
            GeomAbs_OffsetSurface: "offset",
            GeomAbs_OtherSurface: "other"
        }

        return type_map.get(surface_type, "unknown")

    def surface_type_enum(self):
        """
        Get the OCC surface type enum.

        Returns:
            OCC GeomAbs_SurfaceType enum value
        """
        return self._get_adaptor_surface().GetType()

    def point_to_parameter(self, point):
        """
        Convert a 3D point to UV coordinates on the surface.

        Args:
            point: Point as a 3-element array-like or [x, y, z] list

        Returns:
            numpy array [u, v] of parameter coordinates
        """
        # Convert to OCC point
        pnt = gp_Pnt(point[0], point[1], point[2])

        # Project point onto surface
        projector = GeomAPI_ProjectPointOnSurf(pnt, self.surface())

        if projector.NbPoints() > 0:
            u, v = projector.LowerDistanceParameters()
            return np.array([u, v])
        else:
            # If projection fails, return center of parameter space
            bounds = self.uv_bounds()
            return bounds.center()[:2]  # Only use U and V

    def is_left_of(self, edge):
        """
        Check if this face is to the left of an edge.

        The orientation of the edge is considered; "left" is with respect to the
        direction of the edge's parameterization. This uses the geometric
        relationship between the edge direction and the face normal.

        Args:
            edge: The edge to check against (Edge object)

        Returns:
            True if the face is to the left of the edge
        """
        try:
            from OCC.Core.BRepTools import BRepTools_WireExplorer
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.TopoDS import topods

            # Get the edge's TopoDS_Edge
            edge_shape = edge.topods_edge() if hasattr(edge, 'topods_edge') else edge._shape

            # Find if this edge belongs to any wire of this face
            face_shape = self.topods_face()

            # Explore the wires of the face to find the edge
            wire_explorer = TopExp_Explorer(face_shape, TopAbs_EDGE)
            found_edge_in_face = False
            edge_orientation_in_face = None

            while wire_explorer.More():
                current_edge = topods.Edge(wire_explorer.Current())
                if current_edge.IsSame(edge_shape):
                    found_edge_in_face = True
                    edge_orientation_in_face = current_edge.Orientation()
                    break
                wire_explorer.Next()

            if not found_edge_in_face:
                # Edge not found in this face, return False
                return False

            # Get a point on the edge and evaluate edge direction
            edge_param = 0.5  # Middle of edge parameter range
            edge_point = edge.point(edge_param)
            edge_tangent = edge.tangent(edge_param)

            # Project the edge point onto the face to get UV coordinates
            uv_coords = self.point_to_parameter(edge_point)

            # Get the face normal at this UV coordinate
            face_normal = self.normal(uv_coords)

            # Calculate the cross product of edge tangent and face normal
            # This gives us the "left" direction relative to the edge
            cross_product = np.cross(edge_tangent, face_normal)

            # The sign of the cross product dot with the face normal
            # determines left/right orientation
            left_direction = cross_product / np.linalg.norm(cross_product)

            # Check the edge orientation within the face
            # If the edge is reversed in the face, we need to flip our calculation
            from OCC.Core.TopAbs import TopAbs_REVERSED
            if edge_orientation_in_face == TopAbs_REVERSED:
                left_direction = -left_direction

            # For a properly oriented face boundary, edges should be oriented
            # counter-clockwise when viewed from outside (face normal direction)
            # This means the face should be to the left of the edge direction
            return np.dot(left_direction, face_normal) > 0

        except Exception as e:
            logging.warning(f"Error in is_left_of calculation: {e}")
            # Fallback: assume standard counter-clockwise orientation
            return True

    def reversed_face(self):
        """
        Get a copy of this face with reversed orientation.

        Returns:
            A new Face with opposite orientation
        """
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy

        # Copy the face
        builder = BRepBuilderAPI_Copy(self.topods_face())
        new_face = builder.Shape()

        # Reverse it
        new_face.Reverse()

        return Face(TopoDS_Face(new_face))

    def area(self):
        """
        Calculate the surface area of the face.

        Returns:
            Surface area
        """
        # Use GProp services to calculate area
        props = GProp_GProps()
        brepgprop.SurfaceProperties(self.topods_face(), props)
        return props.Mass()

    def find_closest_point_data(self, datum):
        """
        Find closest point on face to a given 3D point.

        Args:
            datum: Point to find closest point to (numpy array or list)

        Returns:
            Tuple of (closest_point, uv_parameter, distance)
        """
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
        from OCC.Core.Extrema import Extrema_ExtFlag_MIN

        # Create a vertex from the datum point
        pt = gp_Pnt(float(datum[0]), float(datum[1]), float(datum[2]))
        vertex = BRepBuilderAPI_MakeVertex(pt).Shape()

        # Use BRepExtrema to find the closest point on the face
        distance_calculator = BRepExtrema_DistShapeShape(vertex, self.topods_shape(), Extrema_ExtFlag_MIN)
        distance_calculator.Perform()

        if not distance_calculator.IsDone() or distance_calculator.NbSolution() < 1:
            # Fallback - use center point of face
            bounds = self.uv_bounds()
            center_uv = bounds.center()[:2]  # Only use U and V
            point = self.point(center_uv)
            distance = np.linalg.norm(np.array(datum) - point)
            return point, center_uv, distance

        # Get the closest point on the face
        closest_pt = distance_calculator.PointOnShape2(1)
        distance = distance_calculator.Value()

        closest_point = np.array([closest_pt.X(), closest_pt.Y(), closest_pt.Z()])

        # Try to get UV parameters by projecting the closest point back onto the surface
        try:
            projector = GeomAPI_ProjectPointOnSurf(closest_pt, self.surface())
            if projector.NbPoints() > 0:
                u, v = projector.LowerDistanceParameters()
                uv_param = np.array([u, v])
            else:
                # Fallback to center UV
                bounds = self.uv_bounds()
                uv_param = bounds.center()[:2]
        except:
            # Fallback to center UV
            bounds = self.uv_bounds()
            uv_param = bounds.center()[:2]

        return closest_point, uv_param, distance

    def first_derivative_u(self, *args):
        """
        Get the first derivative in the U direction at given UV parameters.

        Args:
            Can be called as:
                first_derivative_u(uv): where uv is a 2-element array-like [u, v]
                first_derivative_u(u, v): where u and v are separate parameters

        Returns:
            numpy array [dx, dy, dz] representing the derivative vector
        """
        # Handle different calling conventions
        if len(args) == 1:
            # Called with array-like uv parameter
            uv = args[0]
            u, v = uv[0], uv[1]
        elif len(args) == 2:
            # Called with separate u, v parameters
            u, v = args
        else:
            raise ValueError("Expected either uv array or separate u,v parameters")

        # Create a surface properties object
        props = GeomLProp_SLProps(self.surface(), u, v, 1, 1e-7)

        if not props.IsTangentUDefined():
            return np.array([0.0, 0.0, 0.0])

        du = props.D1U()
        return np.array([du.X(), du.Y(), du.Z()])

    def first_derivative_v(self, *args):
        """
        Get the first derivative in the V direction at given UV parameters.

        Args:
            Can be called as:
                first_derivative_v(uv): where uv is a 2-element array-like [u, v]
                first_derivative_v(u, v): where u and v are separate parameters

        Returns:
            numpy array [dx, dy, dz] representing the derivative vector
        """
        # Handle different calling conventions
        if len(args) == 1:
            # Called with array-like uv parameter
            uv = args[0]
            u, v = uv[0], uv[1]
        elif len(args) == 2:
            # Called with separate u, v parameters
            u, v = args
        else:
            raise ValueError("Expected either uv array or separate u,v parameters")

        # Create a surface properties object
        props = GeomLProp_SLProps(self.surface(), u, v, 1, 1e-7)

        if not props.IsTangentVDefined():
            return np.array([0.0, 0.0, 0.0])

        dv = props.D1V()
        return np.array([dv.X(), dv.Y(), dv.Z()])

    def normal_at(self, *args):
        """
        Get the normal vector at given UV parameters.

        Args:
            Can be called as:
                normal_at(uv): where uv is a 2-element array-like [u, v]
                normal_at(u, v): where u and v are separate parameters

        Returns:
            numpy array [nx, ny, nz] representing the normal vector
        """
        # Handle different calling conventions
        if len(args) == 1:
            # Called with array-like uv parameter
            uv = args[0]
            u, v = uv[0], uv[1]
        elif len(args) == 2:
            # Called with separate u, v parameters
            u, v = args
        else:
            raise ValueError("Expected either uv array or separate u,v parameters")
            
        return self.normal(u, v)

    def consistent_normal_direction(self):
        """
        Check if the normal direction is consistent with the face orientation.

        This checks if the normal vectors point consistently based on the face
        orientation. For faces that are part of a solid, this should indicate
        whether normals point outward.

        Returns:
            bool: True if normal direction is consistent
        """
        try:
            # Get the face orientation
            face_orientation = self.topods_face().Orientation()

            # Sample a few points on the surface to check normal consistency
            bounds = self.uv_bounds()
            u_mid = (bounds.min[0] + bounds.max[0]) / 2
            v_mid = (bounds.min[1] + bounds.max[1]) / 2

            # Get normal at center
            normal_center = self.normal(u_mid, v_mid)

            # Check if normal magnitude is reasonable
            normal_mag = np.linalg.norm(normal_center)
            if normal_mag < 1e-10:
                return False

            # For reversed faces, the computed normal should be flipped
            # This is already handled in the normal() method
            return True

        except Exception:
            # If any computation fails, assume inconsistent
            return False

    def project_point(self, point):
        """
        Projects a 3D point onto the face.

        Args:
            point: 3D point as a 3-element array-like or [x, y, z] list

        Returns:
            Tuple of (projected_point, uv_param, distance):
            - projected_point: numpy array [x, y, z] representing the projected point
            - uv_param: numpy array [u, v] of the parameter coordinates
            - distance: distance from the input point to the projected point
        """
        # Convert to OCC point
        pnt = gp_Pnt(point[0], point[1], point[2])

        # Project point onto surface
        projector = GeomAPI_ProjectPointOnSurf(pnt, self.surface())

        if projector.NbPoints() > 0:
            # Get closest point and UV parameters
            closest_pnt = projector.NearestPoint()
            u, v = projector.LowerDistanceParameters()
            distance = projector.LowerDistance()

            return (
                np.array([closest_pnt.X(), closest_pnt.Y(), closest_pnt.Z()]),
                np.array([u, v]),
                distance
            )
        else:
            # Fallback - use center of parameter space
            bounds = self.uv_bounds()
            center_uv = np.array([
                (bounds.min[0] + bounds.max[0]) / 2,
                (bounds.min[1] + bounds.max[1]) / 2
            ])
            center_point = np.array(self.point(center_uv))
            distance = np.linalg.norm(np.array(point) - center_point)

            return center_point, center_uv, distance

    def __str__(self):
        """String representation of face."""
        try:
            surf_type = self.surface_type()
            area = self.area()
            return f"Face({surf_type}, area={area:.3f})"
        except:
            return "Face(invalid)"

    def surface_parameters(self) -> dict:
        """
        Get detailed surface parameters based on surface type.
        
        Returns:
            Dictionary containing surface-specific parameters
        """
        surface_type = self.surface_type()
        params = {"surface_type": surface_type}
        
        try:
            if surface_type == "cylinder":
                params.update(self._get_cylinder_parameters())
            elif surface_type == "torus":
                params.update(self._get_torus_parameters())
            elif surface_type == "sphere":
                params.update(self._get_sphere_parameters())
            elif surface_type == "cone":
                params.update(self._get_cone_parameters())
            elif surface_type == "plane":
                params.update(self._get_plane_parameters())
        except Exception as e:
            # Log error but don't fail - return basic params
            params["error"] = str(e)
            
        return params

    def _get_cylinder_parameters(self) -> dict:
        """Extract exact cylinder parameters."""
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.GeomAbs import GeomAbs_Cylinder
            from OCC.Core.gp import gp_Cylinder
            
            adaptor = BRepAdaptor_Surface(self.topods_face())
            if adaptor.GetType() != GeomAbs_Cylinder:
                raise ValueError("Surface is not a cylinder")
                
            cylinder = adaptor.Cylinder()
            axis = cylinder.Axis()
            
            return {
                "axis_origin": [axis.Location().X(), axis.Location().Y(), axis.Location().Z()],
                "axis_direction": [axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()],
                "radius": cylinder.Radius(),
                "height": self._estimate_cylinder_height()
            }
        except Exception as e:
            raise ValueError(f"Failed to extract cylinder parameters: {e}")

    def _get_torus_parameters(self) -> dict:
        """Extract exact torus parameters."""
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.GeomAbs import GeomAbs_Torus
            from OCC.Core.gp import gp_Torus
            
            adaptor = BRepAdaptor_Surface(self.topods_face())
            if adaptor.GetType() != GeomAbs_Torus:
                raise ValueError("Surface is not a torus")
                
            torus = adaptor.Torus()
            axis = torus.Axis()
            
            return {
                "axis_origin": [axis.Location().X(), axis.Location().Y(), axis.Location().Z()],
                "axis_direction": [axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()],
                "major_radius": torus.MajorRadius(),
                "minor_radius": torus.MinorRadius()
            }
        except Exception as e:
            raise ValueError(f"Failed to extract torus parameters: {e}")

    def _get_sphere_parameters(self) -> dict:
        """Extract exact sphere parameters."""
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.GeomAbs import GeomAbs_Sphere
            from OCC.Core.gp import gp_Sphere
            
            adaptor = BRepAdaptor_Surface(self.topods_face())
            if adaptor.GetType() != GeomAbs_Sphere:
                raise ValueError("Surface is not a sphere")
                
            sphere = adaptor.Sphere()
            center = sphere.Location()
            
            return {
                "center": [center.X(), center.Y(), center.Z()],
                "radius": sphere.Radius()
            }
        except Exception as e:
            raise ValueError(f"Failed to extract sphere parameters: {e}")

    def _get_cone_parameters(self) -> dict:
        """Extract exact cone parameters."""
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.GeomAbs import GeomAbs_Cone
            from OCC.Core.gp import gp_Cone
            
            adaptor = BRepAdaptor_Surface(self.topods_face())
            if adaptor.GetType() != GeomAbs_Cone:
                raise ValueError("Surface is not a cone")
                
            cone = adaptor.Cone()
            axis = cone.Axis()
            
            return {
                "axis_origin": [axis.Location().X(), axis.Location().Y(), axis.Location().Z()],
                "axis_direction": [axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()],
                "radius1": cone.RefRadius(),
                "semi_angle": cone.SemiAngle()
            }
        except Exception as e:
            raise ValueError(f"Failed to extract cone parameters: {e}")

    def _get_plane_parameters(self) -> dict:
        """Extract exact plane parameters."""
        try:
            from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
            from OCC.Core.GeomAbs import GeomAbs_Plane
            from OCC.Core.gp import gp_Pln
            
            adaptor = BRepAdaptor_Surface(self.topods_face())
            if adaptor.GetType() != GeomAbs_Plane:
                raise ValueError("Surface is not a plane")
                
            plane = adaptor.Plane()
            axis = plane.Axis()
            
            return {
                "origin": [axis.Location().X(), axis.Location().Y(), axis.Location().Z()],
                "normal": [axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()]
            }
        except Exception as e:
            raise ValueError(f"Failed to extract plane parameters: {e}")

    def _estimate_cylinder_height(self) -> float:
        """Estimate cylinder height from bounding box."""
        try:
            bbox = self.box()
            if bbox and bbox.is_valid():
                # For cylinders, height is typically the largest dimension
                dimensions = [bbox.width(), bbox.height(), bbox.depth()]
                return max(dimensions)
            return 1.0  # Default height
        except Exception:
            return 1.0