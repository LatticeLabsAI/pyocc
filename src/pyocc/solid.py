"""
Solid implementation for pyocc.

This module provides the Solid class which represents a closed volume bounded by shells.
"""

import logging

import numpy as np
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.TopoDS import TopoDS_Solid

from .base import (
    BottomUpEdgeIterator,
    BottomUpFaceIterator,
    ShellContainerMixin,
    SurfacePropertiesMixin,
    TriangulatorMixin,
    VertexContainerMixin,
    VolumePropertiesMixin,
    WireContainerMixin,
)
from .shape import Shape


class Solid(
    Shape,
    VertexContainerMixin,
    WireContainerMixin,
    ShellContainerMixin,
    SurfacePropertiesMixin,
    VolumePropertiesMixin,
    TriangulatorMixin,
    BottomUpFaceIterator,
    BottomUpEdgeIterator,
):
    """
    A solid representing a closed volume.

    This class wraps an OCC TopoDS_Solid and provides methods for
    working with solids, including accessing their geometry and topology.
    """

    def __init__(self, topods_solid):
        """
        Initialize a Solid from an OCC solid.

        Args:
            topods_solid: OCC TopoDS_Solid
        """
        if not isinstance(topods_solid, TopoDS_Solid):
            raise TypeError("Expected TopoDS_Solid")

        self._shape = topods_solid

    def topods_shape(self):
        """
        Get the underlying OCC shape object.

        Returns:
            OCC TopoDS_Shape
        """
        return self._shape

    def topods_solid(self):
        """
        Get the underlying OCC solid object.

        Returns:
            OCC TopoDS_Solid
        """
        return self._shape

    def is_valid(self):
        """
        Check if the solid is valid (closed, non-self-intersecting, etc.).

        Returns:
            True if the solid is valid
        """
        checker = BRepCheck_Analyzer(self.topods_shape())
        return checker.IsValid()

    def outer_shell(self):
        """
        Get the outer shell of the solid.

        Returns:
            Shell object representing the outer boundary
        """
        from OCC.Core.BRepClass3d import BRepClass3d_SolidExplorer

        from .shell import Shell

        explorer = BRepClass3d_SolidExplorer(self.topods_solid())
        shell = explorer.OuterShell()

        return Shell(shell)

    def inner_shells(self):
        """
        Get all inner shells (voids) in the solid.

        Returns:
            List of Shell objects representing inner voids
        """

        # The first shell from shell iterator is the outer shell
        shells = list(self.shells())

        if not shells:
            return []

        # All shells except the first (outer) are inner shells
        return shells[1:]

    def has_voids(self):
        """
        Check if the solid has voids (inner shells).

        Returns:
            True if the solid has voids
        """
        return len(list(self.inner_shells())) > 0

    def check_unique_oriented_edges(self):
        """
        Check if each edge in the solid's boundary appears exactly twice
        with opposite orientations.

        This validates the manifold property of a solid where each edge
        should be shared by exactly two faces with opposite orientations.

        Returns:
            True if the condition is met (solid is manifold)
        """
        try:
            from collections import defaultdict

            from OCC.Core.TopAbs import TopAbs_EDGE
            from OCC.Core.TopExp import TopExp_Explorer
            from OCC.Core.TopoDS import topods

            # Dictionary to count edge orientations
            # Key: edge hash, Value: [forward_count, reversed_count]
            edge_orientations = defaultdict(lambda: [0, 0])

            # Explore all edges in the solid
            edge_explorer = TopExp_Explorer(self.topods_shape(), TopAbs_EDGE)

            while edge_explorer.More():
                edge_shape = topods.Edge(edge_explorer.Current())

                # Get a unique identifier for this edge (geometric hash)
                edge_hash = self._get_edge_geometric_hash(edge_shape)

                # Count orientation
                from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED

                orientation = edge_shape.Orientation()

                if orientation == TopAbs_FORWARD:
                    edge_orientations[edge_hash][0] += 1
                elif orientation == TopAbs_REVERSED:
                    edge_orientations[edge_hash][1] += 1
                else:
                    # Internal edges or other orientations
                    # For manifold solids, we shouldn't have these
                    pass

                edge_explorer.Next()

            # Check that each edge appears exactly twice with opposite orientations
            for edge_hash, (forward_count, reversed_count) in edge_orientations.items():
                # For a manifold solid, each edge should appear exactly once
                # in each orientation (shared by exactly 2 faces)
                if forward_count != 1 or reversed_count != 1:
                    return False

            return True

        except Exception as e:
            logging.warning(f"Error checking edge orientations: {e}")
            return False

    def _get_edge_geometric_hash(self, edge_shape):
        """
        Get a geometric hash for an edge to identify identical edges.

        Args:
            edge_shape: TopoDS_Edge

        Returns:
            Hashable identifier for the edge
        """
        try:
            from OCC.Core.BRep import BRep_Tool
            from OCC.Core.TopExp import TopExp

            # Get vertices of the edge
            v1, v2 = TopExp.FirstVertex(edge_shape), TopExp.LastVertex(edge_shape)

            # Get coordinates of vertices
            pnt1 = BRep_Tool.Pnt(v1)
            pnt2 = BRep_Tool.Pnt(v2)

            # Create a hash from the coordinates (with some tolerance)
            tolerance = 1e-6

            # Round coordinates to handle floating point precision
            x1, y1, z1 = (
                round(pnt1.X() / tolerance) * tolerance,
                round(pnt1.Y() / tolerance) * tolerance,
                round(pnt1.Z() / tolerance) * tolerance,
            )
            x2, y2, z2 = (
                round(pnt2.X() / tolerance) * tolerance,
                round(pnt2.Y() / tolerance) * tolerance,
                round(pnt2.Z() / tolerance) * tolerance,
            )

            # Order vertices consistently (smaller coordinates first)
            if (x1, y1, z1) > (x2, y2, z2):
                x1, y1, z1, x2, y2, z2 = x2, y2, z2, x1, y1, z1

            return (x1, y1, z1, x2, y2, z2)

        except Exception:
            # Fallback: use the edge pointer as hash (less reliable)
            return id(edge_shape)

    def union(self, solid2):
        """
        Create a union of this solid with another.

        Can be called as ``a.union(b)`` or ``Solid.union(a, b)``.

        Args:
            solid2: The other solid

        Returns:
            A new Solid that is the union of the inputs
        """
        from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
        from OCC.Core.TopoDS import TopoDS_Compound

        fuse_op = BRepAlgoAPI_Fuse(self.topods_shape(), solid2.topods_shape())
        fuse_op.Build()
        if fuse_op.IsDone():
            result_shape = fuse_op.Shape()
            # Boolean operations can sometimes return compounds
            # If it's a compound with a single solid, extract the solid
            if isinstance(result_shape, TopoDS_Compound):
                # Check if compound contains only solids
                from .compound import Compound

                compound = Compound(result_shape)
                if compound.num_solids() == 1:
                    # Extract the single solid
                    solids = list(compound.solids())
                    return solids[0]
                else:
                    # Multiple solids or mixed types, return as compound
                    return compound
            else:
                # It's a solid, return as expected
                return Solid(result_shape)
        raise RuntimeError("Boolean union operation failed")

    def difference(self, solid2):
        """
        Create a difference of two solids (self - solid2).

        Can be called as ``a.difference(b)`` or ``Solid.difference(a, b)``.

        Args:
            solid2: Solid to subtract

        Returns:
            A new Solid that is the difference of the inputs
        """
        from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCC.Core.TopoDS import TopoDS_Compound

        cut_op = BRepAlgoAPI_Cut(self.topods_shape(), solid2.topods_shape())
        cut_op.Build()
        if cut_op.IsDone():
            result_shape = cut_op.Shape()
            # Boolean operations can sometimes return compounds
            # If it's a compound with a single solid, extract the solid
            if isinstance(result_shape, TopoDS_Compound):
                # Check if compound contains only solids
                from .compound import Compound

                compound = Compound(result_shape)
                if compound.num_solids() == 1:
                    # Extract the single solid
                    solids = list(compound.solids())
                    return solids[0]
                else:
                    # Multiple solids or mixed types, return as compound
                    return compound
            else:
                # It's a solid, return as expected
                return Solid(result_shape)
        raise RuntimeError("Boolean difference operation failed")

    def intersection(self, solid2):
        """
        Create an intersection of this solid with another.

        Can be called as ``a.intersection(b)`` or ``Solid.intersection(a, b)``.

        Args:
            solid2: The other solid

        Returns:
            A new Solid that is the intersection of the inputs
        """
        from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCC.Core.TopoDS import TopoDS_Compound

        common_op = BRepAlgoAPI_Common(self.topods_shape(), solid2.topods_shape())
        common_op.Build()
        if common_op.IsDone():
            result_shape = common_op.Shape()
            # Boolean operations can sometimes return compounds
            # If it's a compound with a single solid, extract the solid
            if isinstance(result_shape, TopoDS_Compound):
                # Check if compound contains only solids
                from .compound import Compound

                compound = Compound(result_shape)
                if compound.num_solids() == 1:
                    # Extract the single solid
                    solids = list(compound.solids())
                    return solids[0]
                else:
                    # Multiple solids or mixed types, return as compound
                    return compound
            else:
                # It's a solid, return as expected
                return Solid(result_shape)
        raise RuntimeError("Boolean intersection operation failed")

    def subtraction(self, solid2):
        """
        Create a subtraction of two solids (self - solid2).

        This is an alias for the difference method.

        Args:
            solid2: Solid to subtract

        Returns:
            A new Solid that is the difference of the inputs
        """
        return self.difference(solid2)

    #
    # Factory methods for creating standard solids
    #

    @staticmethod
    def make_box(dx, dy, dz, corner_point=None):
        """
        Create a box with the given dimensions.

        Args:
            dx: Size in X direction
            dy: Size in Y direction
            dz: Size in Z direction
            corner_point: Corner point [x, y, z] or gp_Pnt, default is None (origin)
                         This is the corner where the box starts, not the center

        Returns:
            Solid representing the box
        """
        from OCC.Core.gp import gp_Pnt

        # Validate dimensions
        if dx <= 0 or dy <= 0 or dz <= 0:
            raise ValueError("Box dimensions must be positive")

        # Handle corner point
        if corner_point is not None:
            if hasattr(corner_point, "X"):  # It's a gp_Pnt
                box = BRepPrimAPI_MakeBox(corner_point, float(dx), float(dy), float(dz)).Solid()
            else:
                # It's an array-like [x, y, z]
                if len(corner_point) != 3:
                    raise ValueError("Corner point must have 3 coordinates")
                x, y, z = corner_point
                corner = gp_Pnt(float(x), float(y), float(z))
                box = BRepPrimAPI_MakeBox(corner, float(dx), float(dy), float(dz)).Solid()
        else:
            # Default is box with one corner at origin
            box = BRepPrimAPI_MakeBox(float(dx), float(dy), float(dz)).Solid()

        return Solid(box)

    def bounding_box(self):
        """
        Get the axis-aligned bounding box of the solid.
        This is an alias for the box() method from BoundingBoxMixin.

        Returns:
            Box object representing the bounding box
        """
        return self.box()

    @staticmethod
    def make_cylinder(radius, height, center=None, axis=None, angle=None):
        """
        Create a cylinder.

        Args:
            radius: Radius of the cylinder (must be positive)
            height: Height of the cylinder (must be positive)
            center: Center point of the base [x, y, z], default is None (origin)
            axis: Direction of the axis [dx, dy, dz], default is None (Z axis)
            angle: Angle for partial cylinder in radians, default is None (full cylinder)

        Returns:
            Solid representing the cylinder
        """
        import math

        from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

        # Validate parameters
        if radius <= 0:
            raise ValueError("Cylinder radius must be positive")
        if height <= 0:
            raise ValueError("Cylinder height must be positive")

        # Default parameters
        if center is None:
            center = [0, 0, 0]
        if axis is None:
            axis = [0, 0, 1]

        # Validate inputs
        if len(center) != 3:
            raise ValueError("Center must have 3 coordinates")
        if len(axis) != 3:
            raise ValueError("Axis must have 3 components")

        # Normalize axis
        axis_mag = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        if axis_mag < 1e-10:
            raise ValueError("Axis vector cannot be zero")

        axis_normalized = [axis[0] / axis_mag, axis[1] / axis_mag, axis[2] / axis_mag]

        # Create coordinate system
        base = gp_Pnt(float(center[0]), float(center[1]), float(center[2]))
        direction = gp_Dir(
            float(axis_normalized[0]), float(axis_normalized[1]), float(axis_normalized[2])
        )
        placement = gp_Ax2(base, direction)

        # Create the cylinder
        if angle is not None:
            if angle <= 0 or angle > 2 * math.pi:
                raise ValueError("Angle must be between 0 and 2π")
            cylinder = BRepPrimAPI_MakeCylinder(
                placement, float(radius), float(height), float(angle)
            ).Solid()
        else:
            cylinder = BRepPrimAPI_MakeCylinder(placement, float(radius), float(height)).Solid()

        return Solid(cylinder)

    @staticmethod
    def make_sphere(radius, center=None, angle1=None, angle2=None, angle3=None):
        """
        Create a sphere or spherical sector.

        Args:
            radius: Radius of the sphere (must be positive)
            center: Center point [x, y, z], default is None (origin)
            angle1: Starting meridian angle in radians, default is None (0)
            angle2: Ending meridian angle in radians, default is None (2π)
            angle3: Ending latitude angle in radians, default is None (π)

        Returns:
            Solid representing the sphere
        """
        import math

        from OCC.Core.gp import gp_Pnt

        # Validate parameters
        if radius <= 0:
            raise ValueError("Sphere radius must be positive")

        # Default parameters
        if center is None:
            center = [0, 0, 0]

        # Validate center
        if len(center) != 3:
            raise ValueError("Center must have 3 coordinates")

        # Create position
        position = gp_Pnt(float(center[0]), float(center[1]), float(center[2]))

        # Create the sphere
        if angle1 is not None or angle2 is not None or angle3 is not None:
            # Create partial sphere
            if angle1 is None:
                angle1 = 0.0
            if angle2 is None:
                angle2 = 2 * math.pi
            if angle3 is None:
                angle3 = math.pi

            # Validate angles
            if angle1 < 0 or angle1 >= 2 * math.pi:
                raise ValueError("angle1 must be between 0 and 2π")
            if angle2 <= angle1 or angle2 > 2 * math.pi:
                raise ValueError("angle2 must be greater than angle1 and at most 2π")
            if angle3 <= 0 or angle3 > math.pi:
                raise ValueError("angle3 must be between 0 and π")

            sphere = BRepPrimAPI_MakeSphere(
                position, float(radius), float(angle1), float(angle2), float(angle3)
            ).Solid()
        else:
            sphere = BRepPrimAPI_MakeSphere(position, float(radius)).Solid()

        return Solid(sphere)

    @staticmethod
    def make_cone(radius1, radius2, height, center=None, axis=None, angle=None):
        """
        Create a cone or frustum.

        Args:
            radius1: Radius of the base (must be non-negative)
            radius2: Radius of the top (must be non-negative)
            height: Height of the cone (must be positive)
            center: Center point of the base [x, y, z], default is None (origin)
            axis: Direction of the axis [dx, dy, dz], default is None (Z axis)
            angle: Angle for partial cone in radians, default is None (full cone)

        Returns:
            Solid representing the cone
        """
        import math

        from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

        # Validate parameters
        if radius1 < 0 or radius2 < 0:
            raise ValueError("Cone radii must be non-negative")
        if radius1 == 0 and radius2 == 0:
            raise ValueError("At least one radius must be positive")
        if height <= 0:
            raise ValueError("Cone height must be positive")

        # Default parameters
        if center is None:
            center = [0, 0, 0]
        if axis is None:
            axis = [0, 0, 1]

        # Validate inputs
        if len(center) != 3:
            raise ValueError("Center must have 3 coordinates")
        if len(axis) != 3:
            raise ValueError("Axis must have 3 components")

        # Normalize axis
        axis_mag = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        if axis_mag < 1e-10:
            raise ValueError("Axis vector cannot be zero")

        axis_normalized = [axis[0] / axis_mag, axis[1] / axis_mag, axis[2] / axis_mag]

        # Create coordinate system
        base = gp_Pnt(float(center[0]), float(center[1]), float(center[2]))
        direction = gp_Dir(
            float(axis_normalized[0]), float(axis_normalized[1]), float(axis_normalized[2])
        )
        placement = gp_Ax2(base, direction)

        # Create the cone
        if angle is not None:
            if angle <= 0 or angle > 2 * math.pi:
                raise ValueError("Angle must be between 0 and 2π")
            cone = BRepPrimAPI_MakeCone(
                placement, float(radius1), float(radius2), float(height), float(angle)
            ).Solid()
        else:
            cone = BRepPrimAPI_MakeCone(
                placement, float(radius1), float(radius2), float(height)
            ).Solid()

        return Solid(cone)

    @staticmethod
    def make_torus(
        major_radius, minor_radius, center=None, axis=None, angle1=None, angle2=None, angle=None
    ):
        """
        Create a torus or partial torus.

        Args:
            major_radius: Distance from center of tube to center of torus (must be positive)
            minor_radius: Radius of the tube (must be positive)
            center: Center point [x, y, z], default is None (origin)
            axis: Direction of the axis [dx, dy, dz], default is None (Z axis)
            angle1: Starting angle in radians, default is None (0)
            angle2: Ending angle in radians, default is None (2π)
            angle: Meridian angle in radians, default is None (2π, full revolution)

        Returns:
            Solid representing the torus
        """
        import math

        from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

        # Validate parameters
        if major_radius <= 0:
            raise ValueError("Major radius must be positive")
        if minor_radius <= 0:
            raise ValueError("Minor radius must be positive")
        if minor_radius >= major_radius:
            raise ValueError("Minor radius must be less than major radius")

        # Default parameters
        if center is None:
            center = [0, 0, 0]
        if axis is None:
            axis = [0, 0, 1]

        # Validate inputs
        if len(center) != 3:
            raise ValueError("Center must have 3 coordinates")
        if len(axis) != 3:
            raise ValueError("Axis must have 3 components")

        # Normalize axis
        axis_mag = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        if axis_mag < 1e-10:
            raise ValueError("Axis vector cannot be zero")

        axis_normalized = [axis[0] / axis_mag, axis[1] / axis_mag, axis[2] / axis_mag]

        # Create coordinate system
        base = gp_Pnt(float(center[0]), float(center[1]), float(center[2]))
        direction = gp_Dir(
            float(axis_normalized[0]), float(axis_normalized[1]), float(axis_normalized[2])
        )
        placement = gp_Ax2(base, direction)

        # Create the torus
        if angle1 is not None and angle2 is not None:
            # Partial torus with sector angles
            if angle1 < 0 or angle1 >= 2 * math.pi:
                raise ValueError("angle1 must be between 0 and 2π")
            if angle2 <= angle1 or angle2 > 2 * math.pi:
                raise ValueError("angle2 must be greater than angle1 and at most 2π")

            if angle is not None:
                if angle <= 0 or angle > 2 * math.pi:
                    raise ValueError("Meridian angle must be between 0 and 2π")
                torus = BRepPrimAPI_MakeTorus(
                    placement,
                    float(major_radius),
                    float(minor_radius),
                    float(angle1),
                    float(angle2),
                    float(angle),
                ).Solid()
            else:
                torus = BRepPrimAPI_MakeTorus(
                    placement,
                    float(major_radius),
                    float(minor_radius),
                    float(angle1),
                    float(angle2),
                ).Solid()
        elif angle is not None:
            # Partial torus with meridian angle only
            if angle <= 0 or angle > 2 * math.pi:
                raise ValueError("Meridian angle must be between 0 and 2π")
            torus = BRepPrimAPI_MakeTorus(
                placement, float(major_radius), float(minor_radius), float(angle)
            ).Solid()
        else:
            # Full torus
            torus = BRepPrimAPI_MakeTorus(
                placement, float(major_radius), float(minor_radius)
            ).Solid()

        return Solid(torus)

    @staticmethod
    def make_from_shape(shape):
        """
        Create a solid from a shape using PyOCC methods.

        Args:
            shape: Shape object to convert to solid

        Returns:
            Solid object or None if conversion fails
        """
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeShell, BRepBuilderAPI_MakeSolid
        from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
        from OCC.Core.TopExp import TopExp_Explorer
        from OCC.Core.TopoDS import topods

        # Get the underlying OCC shape
        occ_shape = shape.topods_shape()

        # Check if it's already a solid
        if occ_shape.ShapeType() == TopAbs_SOLID:
            return Solid(occ_shape)

        # Try to create solid from shell
        if occ_shape.ShapeType() == TopAbs_SHELL:
            shell = topods.Shell(occ_shape)
            solid_maker = BRepBuilderAPI_MakeSolid(shell)
            if solid_maker.IsDone():
                return Solid(solid_maker.Solid())

        # Try to create solid from compound of faces
        faces = []
        explorer = TopExp_Explorer(occ_shape, TopAbs_FACE)
        while explorer.More():
            face = explorer.Current()
            faces.append(face)
            explorer.Next()

        if faces:
            # Create shell from faces
            shell_maker = BRepBuilderAPI_MakeShell()
            for face in faces:
                shell_maker.Add(face)

            if shell_maker.IsDone():
                shell = shell_maker.Shell()
                # Create solid from shell
                solid_maker = BRepBuilderAPI_MakeSolid(shell)
                if solid_maker.IsDone():
                    return Solid(solid_maker.Solid())

        return None

    @staticmethod
    def make_from_shell(shell):
        """
        Create a solid from a shell using PyOCC methods.

        Args:
            shell: Shell object to convert to solid

        Returns:
            Solid object or None if conversion fails
        """
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid

        from .shell import Shell

        if isinstance(shell, Shell):
            occ_shell = shell.topods_shape()
        else:
            occ_shell = shell

        solid_maker = BRepBuilderAPI_MakeSolid(occ_shell)
        if solid_maker.IsDone():
            return Solid(solid_maker.Solid())

        return None

    @staticmethod
    def make_from_faces(faces):
        """
        Create a solid from a list of faces using PyOCC methods.

        Args:
            faces: List of Face objects or TopoDS_Face objects

        Returns:
            Solid object or None if creation fails
        """
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeShell, BRepBuilderAPI_MakeSolid

        if not faces:
            return None

        # Create shell from faces
        shell_maker = BRepBuilderAPI_MakeShell()

        for face in faces:
            if hasattr(face, "topods_shape"):
                # It's a PyOCC Face object
                shell_maker.Add(face.topods_shape())
            else:
                # It's already a TopoDS_Face
                shell_maker.Add(face)

        if shell_maker.IsDone():
            shell = shell_maker.Shell()
            # Create solid from shell
            solid_maker = BRepBuilderAPI_MakeSolid(shell)
            if solid_maker.IsDone():
                return Solid(solid_maker.Solid())

        return None

    def find_closest_point_data(self, datum):
        """
        Find closest point on solid surface to a given 3D point.

        This method searches all faces of the solid to find the point that
        minimizes distance to the input datum point.

        Args:
            datum: Point to find closest point to (numpy array or list of 3 coordinates)

        Returns:
            Tuple of (closest_point, closest_face, distance):
            - closest_point: numpy array [x, y, z] of the closest point
            - closest_face: Face object containing the closest point
            - distance: distance from datum to closest point
        """
        try:
            # Validate input
            if len(datum) != 3:
                raise ValueError("Datum point must have 3 coordinates")

            datum_array = np.array(datum, dtype=float)

            # Search all faces to find closest point
            min_distance = float("inf")
            closest_point = None
            closest_face = None

            # Iterate through all faces
            faces = list(self.faces())
            if not faces:
                # No faces found, return the input point as fallback
                logging.warning("No faces found in solid")
                return datum_array, None, 0.0

            for face in faces:
                try:
                    point, uv, distance = face.find_closest_point_data(datum_array)

                    if distance < min_distance:
                        min_distance = distance
                        closest_point = point
                        closest_face = face

                        # Early termination if we find a point very close
                        if distance < 1e-10:
                            break

                except Exception as e:
                    # Skip this face if there's an error
                    logging.warning(f"Error processing face in closest point search: {e}")
                    continue

            # Check if we found a valid result
            if closest_face is None or closest_point is None:
                # Fallback: return the input point
                logging.warning("Could not find closest point on any face")
                return datum_array, None, 0.0

            return closest_point, closest_face, min_distance

        except Exception as e:
            logging.error(f"Error in find_closest_point_data: {e}")
            # Fallback: return the input point
            return np.array(datum, dtype=float), None, 0.0

    def _detect_shape_type(self):
        """
        Attempt to detect the type of primitive solid this is.

        Uses geometric analysis of faces, edges, and vertices to identify
        common primitive shapes like boxes, cylinders, spheres, etc.

        Returns:
            str: Shape type like 'box', 'cylinder', 'sphere', 'cone', 'torus', or 'complex'
        """
        try:
            faces_list = list(self.faces())
            edges_list = list(self.edges())
            vertices_list = list(self.vertices())

            n_faces = len(faces_list)
            n_edges = len(edges_list)
            n_vertices = len(vertices_list)

            # Analyze face types
            face_types = {}
            for face in faces_list:
                try:
                    surf_type = face.surface_type().lower()
                    face_types[surf_type] = face_types.get(surf_type, 0) + 1
                except Exception:
                    continue

            # Box detection: 6 planar faces, 12 edges, 8 vertices
            if n_faces == 6 and n_edges == 12 and n_vertices == 8:
                if face_types.get("plane", 0) == 6:
                    return "box"

            # Sphere detection: 1 spherical face
            elif n_faces == 1:
                if face_types.get("sphere", 0) == 1:
                    return "sphere"

            # Cylinder detection: 2 planar faces (ends) + 1 cylindrical surface
            elif n_faces == 3:
                if face_types.get("cylinder", 0) == 1 and face_types.get("plane", 0) == 2:
                    return "cylinder"

            # Cone detection: 1 planar face (base) + 1 conical surface
            elif n_faces == 2:
                if face_types.get("cone", 0) == 1 and face_types.get("plane", 0) == 1:
                    return "cone"

            # Torus detection: 1 toroidal face
            elif n_faces == 1:
                if face_types.get("torus", 0) == 1:
                    return "torus"

            # Partial cylinder detection: may have fewer faces
            elif n_faces == 5 and face_types.get("cylinder", 0) == 1:
                # Partial cylinder with additional planar faces
                return "partial_cylinder"

            # Partial sphere detection: multiple faces but includes spherical
            elif face_types.get("sphere", 0) > 0:
                return "partial_sphere"

            # Complex torus: torus with additional features
            elif face_types.get("torus", 0) > 0:
                return "partial_torus"

            # Complex cone: cone with additional features
            elif face_types.get("cone", 0) > 0:
                return "partial_cone"

            # Wedge or partial box: fewer than 6 faces but all planar
            elif face_types.get("plane", 0) == n_faces and n_faces > 3:
                return "wedge"

            # Check for B-spline surfaces (complex geometry)
            elif face_types.get("bspline", 0) > 0 or face_types.get("bezier", 0) > 0:
                return "freeform"

            # Complex geometry with multiple surface types
            elif len(face_types) > 2:
                return "complex"

            # Unknown or simple shape
            else:
                return "unknown"

        except Exception as e:
            logging.warning(f"Error detecting shape type: {e}")
            return "unknown"

    def __str__(self):
        """String representation of solid."""
        try:
            shape_type = self._detect_shape_type()
            n_faces = len(list(self.faces()))
            volume = self.volume()
            has_voids = "with voids" if self.has_voids() else "solid"
            return f"Solid({shape_type}, {n_faces} faces, volume={volume:.3f}, {has_voids})"
        except Exception:
            return "Solid(invalid)"

    def fuse(self, other):
        """
        Fuse this solid with another solid.

        Args:
            other: Another Solid object

        Returns:
            A new Solid representing the union
        """
        return Solid.union(self, other)

    def clean(self):
        """
        Clean the solid by removing redundant geometry.

        Returns:
            A new cleaned Solid
        """
        # For now, return self as cleaning is not implemented
        # This is a placeholder for the interface expected by Workplane
        return self
