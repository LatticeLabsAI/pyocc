"""
Base class for all geometric shapes in pyocc.

This module provides the Shape class, which is the fundamental base class
that all specific shape types inherit from. It wraps an OpenCASCADE TopoDS_Shape
and provides common functionality for geometry operations.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepTools import breptools
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopAbs import (
    TopAbs_COMPOUND,
    TopAbs_COMPSOLID,
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Iterator, TopoDS_Shape, topods

# The concrete shape wrappers (Vertex, Edge, Wire, Face, Shell, Solid, Compound) all subclass
# Shape, so they import this module. To avoid the resulting import cycle they are imported lazily
# inside pyocc_shape() rather than at module top level.
from .base import BoundingBoxMixin, EdgeContainerMixin, FaceContainerMixin


class Shape(FaceContainerMixin, EdgeContainerMixin, BoundingBoxMixin):
    """
    Base class for all shape types in pyocc.

    This class wraps an OpenCASCADE TopoDS_Shape and provides common functionality
    for all shape types. It should not be instantiated directly but rather through
    its subclasses (Vertex, Edge, Wire, Face, Shell, Solid, Compound).
    """

    def __init__(self, topods_shape: TopoDS_Shape):
        """
        Construct a Shape from a TopoDS_Shape.

        Args:
            topods_shape: The underlying OpenCASCADE shape object
        """
        self._shape = topods_shape
        self._top_exp = None  # Lazy initialization of topology explorer

    def topods_shape(self) -> TopoDS_Shape:
        """
        Get the underlying OpenCASCADE shape object.

        Returns:
            TopoDS_Shape: The raw OpenCASCADE shape
        """
        return self._shape

    def topods_vertex(self):
        """
        Get this shape as a TopoDS_Vertex using proper type conversion.

        Returns:
            OCC TopoDS_Vertex
        """
        return topods.Vertex(self._shape)

    def topods_edge(self):
        """
        Get this shape as a TopoDS_Edge using proper type conversion.

        Returns:
            OCC TopoDS_Edge
        """
        return topods.Edge(self._shape)

    def topods_wire(self):
        """
        Get this shape as a TopoDS_Wire using proper type conversion.

        Returns:
            OCC TopoDS_Wire
        """
        return topods.Wire(self._shape)

    def topods_face(self):
        """
        Get this shape as a TopoDS_Face using proper type conversion.

        Returns:
            OCC TopoDS_Face
        """
        return topods.Face(self._shape)

    def topods_shell(self):
        """
        Get this shape as a TopoDS_Shell using proper type conversion.

        Returns:
            OCC TopoDS_Shell
        """
        return topods.Shell(self._shape)

    def topods_solid(self):
        """
        Get this shape as a TopoDS_Solid using proper type conversion.

        Returns:
            OCC TopoDS_Solid
        """
        return topods.Solid(self._shape)

    def topods_compound(self):
        """
        Get this shape as a TopoDS_Compound using proper type conversion.

        Returns:
            OCC TopoDS_Compound
        """
        return topods.Compound(self._shape)

    @classmethod
    def pyocc_shape(cls, topods_shape: TopoDS_Shape):
        """
        Factory method to create the appropriate pyocc wrapper based on shape type.

        Args:
            topods_shape: The OpenCASCADE shape to wrap

        Returns:
            The appropriate pyocc shape wrapper (Vertex, Edge, etc.)
        """

        shape_type = topods_shape.ShapeType()

        # Down-cast the generic TopoDS_Shape to its concrete type before wrapping.
        # A shape obtained from a file reader or a topology explorer reports the
        # right ShapeType() but is still a plain TopoDS_Shape, which the concrete
        # wrappers' isinstance() checks would otherwise reject.
        if shape_type == TopAbs_VERTEX:
            # Import Vertex here to avoid circular import
            from .vertex import Vertex

            return Vertex(topods.Vertex(topods_shape))
        elif shape_type == TopAbs_EDGE:
            # Import Edge here to avoid circular import
            from .edge import Edge

            return Edge(topods.Edge(topods_shape))
        elif shape_type == TopAbs_WIRE:
            # Import Wire here to avoid circular import
            from .wire import Wire

            return Wire(topods.Wire(topods_shape))
        elif shape_type == TopAbs_FACE:
            # Import Face here to avoid circular import
            from .face import Face

            return Face(topods.Face(topods_shape))
        elif shape_type == TopAbs_SHELL:
            from .shell import Shell

            return Shell(topods.Shell(topods_shape))
        elif shape_type == TopAbs_SOLID:
            # Import Solid here to avoid circular import
            from .solid import Solid

            return Solid(topods.Solid(topods_shape))
        elif shape_type == TopAbs_COMPOUND:
            # Import Compound here to avoid circular import
            from .compound import Compound

            return Compound(topods.Compound(topods_shape))
        elif shape_type == TopAbs_COMPSOLID:
            # Import Compound here to avoid circular import
            from .compound import Compound

            return Compound(topods.CompSolid(topods_shape))
        else:
            # Default to base Shape class if we don't have a specific wrapper
            return Shape(topods_shape)

    @classmethod
    def create_from_topods(cls, topods_shape: TopoDS_Shape):
        """
        Wrap a raw OpenCASCADE ``TopoDS_Shape`` in the appropriate pyocc class.

        Alias for :meth:`pyocc_shape`; used by the STL/BREP loaders in ``io.py``.

        Args:
            topods_shape: The OpenCASCADE shape to wrap

        Returns:
            The appropriate pyocc shape wrapper for the shape's type
        """
        return cls.pyocc_shape(topods_shape)

    def __hash__(self) -> int:
        """
        Hash function for Shape objects. Enables shapes to be used in sets and as dict keys.

        Returns:
            int: Hash value based on the underlying shape
        """
        # Use the memory address of the shape as a hash
        return hash(id(self._shape))

    def __eq__(self, other: "Shape") -> bool:
        """
        Equality comparison for Shape objects.

        Args:
            other: Another Shape object to compare with

        Returns:
            bool: True if the shapes are equal, False otherwise
        """
        if not isinstance(other, Shape):
            return False

        # Use IsSame for exact pointer comparison
        return self._shape.IsSame(other._shape)

    def reversed(self) -> bool:
        """
        Check if the shape orientation is reversed.

        Returns:
            bool: True if the shape orientation is reversed, False otherwise
        """
        return bool(self._shape.Orientation())

    def find_closest_point_data(
        self, datum: Union[Tuple[float, float, float], List[float], np.ndarray]
    ) -> Optional[Dict]:
        """
        Find the closest point on this shape to a given point.

        Args:
            datum: A 3D point as a tuple, list, or numpy array

        Returns:
            Tuple of (point, sub_shape, distance):
            - point: numpy array [x, y, z] of the closest point
            - sub_shape: the pyocc sub-shape where the closest point was found
            - distance: distance from datum to the closest point
            None if no solution found
        """
        # Convert input point to gp_Pnt
        if isinstance(datum, np.ndarray):
            pnt = gp_Pnt(float(datum[0]), float(datum[1]), float(datum[2]))
        else:
            pnt = gp_Pnt(float(datum[0]), float(datum[1]), float(datum[2]))

        # Create a simple vertex shape for comparison
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex

        target_vertex_shape = BRepBuilderAPI_MakeVertex(pnt).Shape()

        # Create BRepExtrema to find closest point
        extrema = BRepExtrema_DistShapeShape(self._shape, target_vertex_shape)
        extrema.Perform()

        if extrema.NbSolution() > 0:
            # Get the first solution (they should all have the same minimum distance)
            min_dist = extrema.Value()

            # Extract solution data
            closest_pnt = extrema.PointOnShape1(1)  # 1-indexed
            closest_shape = extrema.SupportOnShape1(1)

            return (
                np.array([closest_pnt.X(), closest_pnt.Y(), closest_pnt.Z()]),
                Shape.pyocc_shape(closest_shape),
                min_dist,
            )
        else:
            return None

    def valid(self) -> bool:
        """
        Validate the shape geometry using OCC's analyzer.

        Returns:
            bool: True if the shape is valid, False otherwise
        """
        analyzer = BRepCheck_Analyzer(self._shape)
        return analyzer.IsValid()

    def translate(
        self, offset: Union[Tuple[float, float, float], List[float], np.ndarray]
    ) -> "Shape":
        """
        Translate the shape by a given vector.

        Args:
            offset: Translation vector as tuple, list, or numpy array

        Returns:
            Shape: New shape with the translation applied
        """
        # Create translation vector
        if isinstance(offset, np.ndarray):
            vec = gp_Vec(float(offset[0]), float(offset[1]), float(offset[2]))
        else:
            vec = gp_Vec(float(offset[0]), float(offset[1]), float(offset[2]))

        # Create transformation
        trsf = gp_Trsf()
        trsf.SetTranslation(vec)

        # Apply transformation
        brep_transform = BRepBuilderAPI_Transform(self._shape, trsf, True)  # True = make copy
        new_shape = brep_transform.Shape()

        # Return new shape with same wrapper type
        return self.__class__(new_shape)

    def rotate_axis_angle(
        self,
        axis: Tuple[float, float, float],
        angle: float,
        origin: Tuple[float, float, float] = (0, 0, 0),
    ) -> "Shape":
        """
        Rotate the shape around an axis by a specified angle.

        Args:
            axis: Rotation axis as a 3D vector
            angle: Rotation angle in radians
            origin: Origin point for the rotation axis

        Returns:
            Shape: New shape with the rotation applied
        """
        # Create axis
        pnt = gp_Pnt(float(origin[0]), float(origin[1]), float(origin[2]))
        dir_vec = gp_Dir(float(axis[0]), float(axis[1]), float(axis[2]))
        ax1 = gp_Ax1(pnt, dir_vec)

        # Create transformation
        trsf = gp_Trsf()
        trsf.SetRotation(ax1, angle)

        # Apply transformation
        brep_transform = BRepBuilderAPI_Transform(self._shape, trsf, True)  # True = make copy
        new_shape = brep_transform.Shape()

        # Return new shape with same wrapper type
        return self.__class__(new_shape)

    def rotate_euler_angles(self, angles: Tuple[float, float, float]) -> "Shape":
        """
        Rotate the shape using Euler angles.

        Args:
            angles: Euler angles (rx, ry, rz) in radians

        Returns:
            Shape: New shape with the rotation applied
        """
        # Create transformation
        trsf = gp_Trsf()
        trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), angles[0])

        # Apply y-rotation
        trsf_y = gp_Trsf()
        trsf_y.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)), angles[1])
        trsf.Multiply(trsf_y)

        # Apply z-rotation
        trsf_z = gp_Trsf()
        trsf_z.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), angles[2])
        trsf.Multiply(trsf_z)

        # Apply transformation
        brep_transform = BRepBuilderAPI_Transform(self._shape, trsf, True)  # True = make copy
        new_shape = brep_transform.Shape()

        # Return new shape with same wrapper type
        return self.__class__(new_shape)

    def scale(
        self, scale_vector: Union[float, Tuple[float, float, float], List[float], np.ndarray]
    ) -> "Shape":
        """
        Scale the shape.

        Args:
            scale_vector: Scale factor (uniform if float, per-axis if sequence)

        Returns:
            Shape: New shape with the scaling applied
        """
        # Create transformation
        trsf = gp_Trsf()

        if isinstance(scale_vector, (int, float)):
            # Uniform scaling
            trsf.SetScaleFactor(float(scale_vector))
        else:
            # Non-uniform scaling - this is more complex in OCC
            # We need to apply a general transformation
            if isinstance(scale_vector, np.ndarray):
                sx, sy, sz = float(scale_vector[0]), float(scale_vector[1]), float(scale_vector[2])
            else:
                sx, sy, sz = float(scale_vector[0]), float(scale_vector[1]), float(scale_vector[2])

            # Create a transformation matrix for non-uniform scaling
            # OCC uses a 3x4 transformation matrix [R|t] where R is 3x3 rotation/scale and t is translation
            trsf.SetValues(
                sx,
                0.0,
                0.0,
                0.0,  # First row: sx, 0, 0, tx
                0.0,
                sy,
                0.0,
                0.0,  # Second row: 0, sy, 0, ty
                0.0,
                0.0,
                sz,
                0.0,  # Third row: 0, 0, sz, tz
            )

        # Apply transformation
        brep_transform = BRepBuilderAPI_Transform(self._shape, trsf, True)  # True = make copy
        new_shape = brep_transform.Shape()

        # Return new shape with same wrapper type
        return self.__class__(new_shape)

    def transform(self, matrix: Union[List[float], np.ndarray]) -> "Shape":
        """
        Apply a 3x4 transformation matrix to the shape.

        Args:
            matrix: 3x4 transformation matrix (row-major)

        Returns:
            Shape: New shape with the transformation applied
        """
        # Convert matrix to flat list if numpy array
        if isinstance(matrix, np.ndarray):
            matrix = matrix.flatten().tolist()

        # Create transformation
        trsf = gp_Trsf()
        trsf.SetValues(
            matrix[0],
            matrix[1],
            matrix[2],
            matrix[3],
            matrix[4],
            matrix[5],
            matrix[6],
            matrix[7],
            matrix[8],
            matrix[9],
            matrix[10],
            matrix[11],
        )

        # Apply transformation
        brep_transform = BRepBuilderAPI_Transform(self._shape, trsf, True)  # True = make copy
        new_shape = brep_transform.Shape()

        # Return new shape with same wrapper type
        return self.__class__(new_shape)

    def set_transform_to_identity(self) -> "Shape":
        """
        Remove assembly transforms (useful when working with STEP files).

        Returns:
            Shape: New shape with identity transform
        """
        trsf = gp_Trsf()  # Identity transform by default
        brep_transform = BRepBuilderAPI_Transform(self._shape, trsf, True)  # True = make copy
        new_shape = brep_transform.Shape()

        # Return new shape with same wrapper type
        return self.__class__(new_shape)

    def convert_geometric_identity_transforms_to_identity(self, tolerance: float = 1e-6) -> "Shape":
        """
        Clean up 'nearly identity' transforms.

        This method recursively examines all sub-shapes and their transforms,
        converting any transforms that are within tolerance of the identity
        transform to actual identity transforms. This is useful for cleaning
        up STEP files that may have accumulated numerical errors.

        Args:
            tolerance: Tolerance for considering a transform as identity

        Returns:
            Shape: New shape with cleaned up transforms
        """
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopLoc import TopLoc_Location

        def is_nearly_identity(location: TopLoc_Location, tol: float) -> bool:
            """Check if a location transform is nearly identity within tolerance."""
            if location.IsIdentity():
                return True

            trsf = location.Transformation()

            # Check if transformation matrix is close to identity
            # Identity matrix should have:
            # - Diagonal elements close to 1.0
            # - Off-diagonal elements close to 0.0
            # - Translation components close to 0.0

            # Get the 3x4 transformation matrix values
            matrix_values = []
            for i in range(1, 4):  # Rows 1-3 (OCC is 1-indexed)
                for j in range(1, 5):  # Columns 1-4
                    matrix_values.append(trsf.Value(i, j))

            # Expected identity matrix: [1,0,0,0, 0,1,0,0, 0,0,1,0]
            identity_values = [
                1.0,
                0.0,
                0.0,
                0.0,  # Row 1: [1, 0, 0, 0]
                0.0,
                1.0,
                0.0,
                0.0,  # Row 2: [0, 1, 0, 0]
                0.0,
                0.0,
                1.0,
                0.0,  # Row 3: [0, 0, 1, 0]
            ]

            # Check if all values are within tolerance of identity
            for actual, expected in zip(matrix_values, identity_values, strict=True):
                if abs(actual - expected) > tol:
                    return False

            return True

        def clean_shape_recursively(shape: TopoDS_Shape) -> TopoDS_Shape:
            """Recursively clean transforms in a shape."""
            # Get the current location
            location = shape.Location()

            # If the location is nearly identity, set it to actual identity
            if is_nearly_identity(location, tolerance):
                cleaned_shape = shape.Located(TopLoc_Location())  # Identity location
            else:
                cleaned_shape = shape

            # If this is a compound shape, recursively clean its children
            shape_type = cleaned_shape.ShapeType()

            if shape_type in (TopAbs_COMPOUND, TopAbs_COMPSOLID):
                # Build a new compound with cleaned sub-shapes
                builder = BRep_Builder()
                new_compound = TopoDS_Compound()
                builder.MakeCompound(new_compound)

                # Iterate through children and clean them
                iterator = TopoDS_Iterator(cleaned_shape)
                while iterator.More():
                    child_shape = iterator.Value()
                    cleaned_child = clean_shape_recursively(child_shape)
                    builder.Add(new_compound, cleaned_child)
                    iterator.Next()

                return new_compound
            else:
                # For non-compound shapes, check if we have sub-shapes to clean
                has_children = False
                iterator = TopoDS_Iterator(cleaned_shape)
                if iterator.More():
                    has_children = True

                if has_children:
                    # This shape has sub-shapes, so we need to rebuild it
                    # with cleaned sub-shapes. This is complex and shape-type specific.
                    # For now, we'll return the shape with just the location cleaned.
                    return cleaned_shape
                else:
                    # Leaf shape, just return with cleaned location
                    return cleaned_shape

        try:
            # Clean the shape recursively
            cleaned_topods_shape = clean_shape_recursively(self._shape)

            # Return new shape with same wrapper type
            return self.__class__(cleaned_topods_shape)

        except Exception:
            # If cleaning fails for any reason, return the original shape
            return self

    def save_to_occ_native(self, filename: str) -> bool:
        """
        Save to binary .brep format (much faster than STEP).

        Args:
            filename: Path to save the .brep file

        Returns:
            bool: True if save was successful, False otherwise
        """
        try:
            # Use the simpler filename-based overload
            from OCC.Core.Message import Message_ProgressRange

            progress = Message_ProgressRange()
            breptools.Write(self._shape, filename, progress)
            return True
        except Exception:
            return False

    @staticmethod
    @staticmethod
    def save_shapes_to_occ_native(filename: str, shapes: List["Shape"]) -> bool:
        """
        Save multiple shapes to a binary .brep file.

        Args:
            filename: Path to save the .brep file
            shapes: List of shapes to save

        Returns:
            bool: True if save was successful, False otherwise
        """
        try:
            # Create a compound of all shapes
            from OCC.Core.BRep import BRep_Builder

            compound = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(compound)

            for shape in shapes:
                builder.Add(compound, shape.topods_shape())

            # Save the compound using the same approach as single shape
            from OCC.Core.Message import Message_ProgressRange

            progress = Message_ProgressRange()
            breptools.Write(compound, filename, progress)
            return True
        except Exception:
            return False

    def shape_type(self):
        """
        Get the shape type as a string.

        Returns:
            str: Shape type as string ('vertex', 'edge', 'wire', 'face', 'shell', 'solid', 'compound')
        """
        shape_type = self._shape.ShapeType()

        if shape_type == TopAbs_VERTEX:
            return "vertex"
        elif shape_type == TopAbs_EDGE:
            return "edge"
        elif shape_type == TopAbs_WIRE:
            return "wire"
        elif shape_type == TopAbs_FACE:
            return "face"
        elif shape_type == TopAbs_SHELL:
            return "shell"
        elif shape_type == TopAbs_SOLID:
            return "solid"
        elif shape_type in (TopAbs_COMPOUND, TopAbs_COMPSOLID):
            return "compound"
        else:
            return "unknown"

    def is_face(self):
        """Check if this shape is a face."""
        return self._shape.ShapeType() == TopAbs_FACE

    def is_wire(self):
        """Check if this shape is a wire."""
        return self._shape.ShapeType() == TopAbs_WIRE

    def is_solid(self):
        """Check if this shape is a solid."""
        return self._shape.ShapeType() == TopAbs_SOLID

    def is_edge(self):
        """Check if this shape is an edge."""
        return self._shape.ShapeType() == TopAbs_EDGE

    def is_vertex(self):
        """Check if this shape is a vertex."""
        return self._shape.ShapeType() == TopAbs_VERTEX

    def is_shell(self):
        """Check if this shape is a shell."""
        return self._shape.ShapeType() == TopAbs_SHELL

    def is_compound(self):
        """Check if this shape is a compound."""
        return self._shape.ShapeType() in (TopAbs_COMPOUND, TopAbs_COMPSOLID)

    def _get_shape_type_constant(self, shape_type_str):
        """
        Get the OpenCASCADE shape type constant from a string.

        Args:
            shape_type_str: String representation of shape type ('vertex', 'edge', 'wire', 'face', 'shell', 'solid', 'compound')

        Returns:
            OpenCASCADE shape type constant
        """
        if shape_type_str == "vertex":
            return TopAbs_VERTEX
        elif shape_type_str == "edge":
            return TopAbs_EDGE
        elif shape_type_str == "wire":
            return TopAbs_WIRE
        elif shape_type_str == "face":
            return TopAbs_FACE
        elif shape_type_str == "shell":
            return TopAbs_SHELL
        elif shape_type_str == "solid":
            return TopAbs_SOLID
        elif shape_type_str == "compound":
            return TopAbs_COMPOUND
        else:
            raise ValueError(f"Unknown shape type: {shape_type_str}")

    def cast_to_face(self):
        """
        Cast this shape to a TopoDS_Face.

        Returns:
            TopoDS_Face if the shape is a face, None otherwise
        """
        if self.is_face():
            from OCC.Core.TopoDS import topods

            return topods.Face(self._shape)
        return None

    def cast_to_wire(self):
        """
        Cast this shape to a TopoDS_Wire.

        Returns:
            TopoDS_Wire if the shape is a wire, None otherwise
        """
        if self.is_wire():
            from OCC.Core.TopoDS import topods

            return topods.Wire(self._shape)
        return None

    def cast_to_edge(self):
        """
        Cast this shape to a TopoDS_Edge.

        Returns:
            TopoDS_Edge if the shape is an edge, None otherwise
        """
        if self.is_edge():
            from OCC.Core.TopoDS import topods

            return topods.Edge(self._shape)
        return None

    def cast_to_vertex(self):
        """
        Cast this shape to a TopoDS_Vertex.

        Returns:
            TopoDS_Vertex if the shape is a vertex, None otherwise
        """
        if self.is_vertex():
            from OCC.Core.TopoDS import topods

            return topods.Vertex(self._shape)
        return None
