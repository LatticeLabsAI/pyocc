"""
Plane class for parametric CAD operations.
"""

from typing import Optional

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

from .shape import Shape


class Plane(Shape):
    """
    A plane in 3D space.
    """

    def __init__(self, plane=None, origin=(0, 0, 0), normal=(0, 0, 1)):
        """
        Initialize a plane.

        Args:
            plane: An existing plane or plane name (XY, YZ, ZX)
            origin: The origin point of the plane
            normal: The normal vector of the plane
        """
        if origin is None or normal is None:
            raise ValueError("Origin and normal must not be None")
        if isinstance(plane, str):
            # Handle named planes
            if plane.upper() == "XY":
                self._create_xy_plane(origin)
            elif plane.upper() == "YZ":
                self._create_yz_plane(origin)
            elif plane.upper() == "ZX":
                self._create_zx_plane(origin)
            else:
                raise ValueError(f"Unknown plane name: {plane}")
        elif isinstance(plane, gp_Pln):
            # Use existing OCC plane
            self.plane = plane
        elif plane is None:
            # Create from origin and normal
            origin_pnt = gp_Pnt(origin[0], origin[1], origin[2])
            normal_dir = gp_Dir(normal[0], normal[1], normal[2])
            self.plane = gp_Pln(origin_pnt, normal_dir)
        else:
            raise ValueError("Invalid plane specification")
        # Set public origin and normal attributes for compatibility with Workplane and downstream code
        self.origin = self.get_origin()
        self.normal = self.get_normal()

    def _create_xy_plane(self, origin=(0, 0, 0)):
        """Create an XY plane at the given origin."""
        origin_pnt = gp_Pnt(origin[0], origin[1], origin[2])
        normal_dir = gp_Dir(0, 0, 1)
        self.plane = gp_Pln(origin_pnt, normal_dir)

    def _create_yz_plane(self, origin=(0, 0, 0)):
        """Create a YZ plane at the given origin."""
        origin_pnt = gp_Pnt(origin[0], origin[1], origin[2])
        normal_dir = gp_Dir(1, 0, 0)
        self.plane = gp_Pln(origin_pnt, normal_dir)

    def _create_zx_plane(self, origin=(0, 0, 0)):
        """Create a ZX plane at the given origin."""
        origin_pnt = gp_Pnt(origin[0], origin[1], origin[2])
        normal_dir = gp_Dir(0, 1, 0)
        self.plane = gp_Pln(origin_pnt, normal_dir)

    def get_origin(self):
        """Get the origin point of the plane."""
        loc = self.plane.Location()
        return (loc.X(), loc.Y(), loc.Z())

    def get_normal(self):
        """Get the normal vector of the plane."""
        dir = self.plane.Axis().Direction()
        return (dir.X(), dir.Y(), dir.Z())

    def distance_to_point(self, point):
        """Calculate the distance from the plane to a point."""
        pnt = gp_Pnt(point[0], point[1], point[2])
        return self.plane.Distance(pnt)

    def project_point(self, point):
        """Project a point onto the plane using numpy math."""
        point_vec = np.array(point)
        origin_vec = np.array(self.get_origin())
        normal_vec = np.array(self.get_normal())
        to_point = point_vec - origin_vec
        distance = np.dot(to_point, normal_vec)
        projected = point_vec - distance * normal_vec
        return tuple(projected)

    @staticmethod
    def _extract_gp_pln_from_shape(shape):
        """Extract a gp_Pln from a planar face shape."""
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
        from OCC.Core.Geom import Handle_Geom_Plane  # type: ignore
        from OCC.Core.GeomAbs import GeomAbs_Plane
        from OCC.Core.TopoDS import topods

        face = topods.Face(shape)
        surf = BRep_Tool.Surface(face)
        adaptor = BRepAdaptor_Surface(face)
        if adaptor.GetType() != GeomAbs_Plane:
            raise RuntimeError("Transformed shape is not a planar face")
        geom_plane_handle = Handle_Geom_Plane.DownCast(surf)  # type: ignore
        if geom_plane_handle is None or geom_plane_handle.IsNull():
            raise RuntimeError("Failed to extract Geom_Plane from surface")
        return geom_plane_handle.Pln()

    def rotate_about_axis(
        self, axis_point: tuple, axis_direction: tuple, angle_degrees: float
    ) -> "Plane":
        """
        Rotate the plane about an arbitrary axis.
        """
        axis_pnt = gp_Pnt(axis_point[0], axis_point[1], axis_point[2])
        axis_dir = gp_Dir(axis_direction[0], axis_direction[1], axis_direction[2])
        rotation_axis = gp_Ax1(axis_pnt, axis_dir)
        trsf = gp_Trsf()
        trsf.SetRotation(rotation_axis, np.radians(angle_degrees))
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace

        # Make a face from the plane
        face = BRepBuilderAPI_MakeFace(self.plane, -1e3, 1e3, -1e3, 1e3).Face()
        transformer = BRepBuilderAPI_Transform(face, trsf)
        if not transformer.IsDone():
            raise RuntimeError("Plane rotation failed")
        transformed_shape = transformer.Shape()
        new_gp_pln = self._extract_gp_pln_from_shape(transformed_shape)
        return Plane(plane=new_gp_pln)

    def rotate_about_x_axis(self, angle_degrees: float) -> "Plane":
        """
        Rotate the plane about the X-axis.

        Args:
            angle_degrees: Rotation angle in degrees

        Returns:
            New rotated Plane
        """
        return self.rotate_about_axis((0, 0, 0), (1, 0, 0), angle_degrees)

    def rotate_about_y_axis(self, angle_degrees: float) -> "Plane":
        """
        Rotate the plane about the Y-axis.

        Args:
            angle_degrees: Rotation angle in degrees

        Returns:
            New rotated Plane
        """
        return self.rotate_about_axis((0, 0, 0), (0, 1, 0), angle_degrees)

    def rotate_about_z_axis(self, angle_degrees: float) -> "Plane":
        """
        Rotate the plane about the Z-axis.

        Args:
            angle_degrees: Rotation angle in degrees

        Returns:
            New rotated Plane
        """
        return self.rotate_about_axis((0, 0, 0), (0, 0, 1), angle_degrees)

    def translate(self, translation: tuple) -> "Plane":
        """
        Translate the plane by a vector.
        """
        trsf = gp_Trsf()
        vec = gp_Vec(translation[0], translation[1], translation[2])
        trsf.SetTranslation(vec)
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace

        face = BRepBuilderAPI_MakeFace(self.plane, -1e3, 1e3, -1e3, 1e3).Face()
        transformer = BRepBuilderAPI_Transform(face, trsf)
        if not transformer.IsDone():
            raise RuntimeError("Plane translation failed")
        transformed_shape = transformer.Shape()
        new_gp_pln = self._extract_gp_pln_from_shape(transformed_shape)
        return Plane(plane=new_gp_pln)

    def transform(
        self, translation: Optional[tuple] = None, rotation_matrix: Optional[np.ndarray] = None
    ) -> "Plane":
        """
        Transform the plane with translation and/or rotation.
        """
        trsf = gp_Trsf()
        if rotation_matrix is not None:
            angle = np.arccos((np.trace(rotation_matrix) - 1) / 2)
            if abs(angle) > 1e-6:
                axis = np.array(
                    [
                        rotation_matrix[2, 1] - rotation_matrix[1, 2],
                        rotation_matrix[0, 2] - rotation_matrix[2, 0],
                        rotation_matrix[1, 0] - rotation_matrix[0, 1],
                    ]
                )
                axis = axis / np.linalg.norm(axis)
                rot_axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(axis[0], axis[1], axis[2]))
                rot_trsf = gp_Trsf()
                rot_trsf.SetRotation(rot_axis, angle)
                trsf.Multiply(rot_trsf)
        if translation is not None:
            vec = gp_Vec(translation[0], translation[1], translation[2])
            trans_trsf = gp_Trsf()
            trans_trsf.SetTranslation(vec)
            trsf.Multiply(trans_trsf)
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace

        face = BRepBuilderAPI_MakeFace(self.plane, -1e3, 1e3, -1e3, 1e3).Face()
        transformer = BRepBuilderAPI_Transform(face, trsf)
        if not transformer.IsDone():
            raise RuntimeError("Plane transformation failed")
        transformed_shape = transformer.Shape()
        new_gp_pln = self._extract_gp_pln_from_shape(transformed_shape)
        return Plane(plane=new_gp_pln)

    def get_plane_equation(self) -> tuple:
        """
        Get plane equation coefficients Ax + By + Cz + D = 0.

        Returns:
            Tuple of (A, B, C, D) coefficients
        """
        pos = self.plane.Position()
        origin = pos.Location()
        normal = pos.Direction()

        A = normal.X()
        B = normal.Y()
        C = normal.Z()
        D = -(A * origin.X() + B * origin.Y() + C * origin.Z())

        return (A, B, C, D)

    def get_plane_properties(self) -> dict:
        """
        Get comprehensive plane properties.

        Returns:
            Dictionary containing plane properties
        """
        A, B, C, D = self.get_plane_equation()

        return {
            "origin": self.origin,
            "normal": self.normal,
            "equation": {"A": A, "B": B, "C": C, "D": D},
        }

    def create_offset_plane(self, distance: float) -> "Plane":
        """
        Create an offset plane parallel to this plane.

        Args:
            distance: Distance to offset (positive in normal direction)

        Returns:
            New offset Plane
        """
        if distance == 0:
            return Plane(origin=self.origin, normal=self.normal)

        # Calculate new origin by moving along normal direction
        normal_vec = np.array(self.normal)
        origin_vec = np.array(self.origin)
        offset_vec = distance * normal_vec
        new_origin = origin_vec + offset_vec

        return Plane(origin=tuple(new_origin), normal=self.normal)
