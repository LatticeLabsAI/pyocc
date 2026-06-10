"""
Compound implementation for pyocc.

This module provides the Compound class which represents a collection of shapes
that can be worked with as a single entity.
"""
import logging
import numpy as np
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_CompSolid
from OCC.Core.BRep import BRep_Tool, BRep_Builder
from OCC.Core.BRepTools import BRepTools_ShapeSet
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.TopAbs import (
    TopAbs_FACE, TopAbs_EDGE, TopAbs_SHELL,
    TopAbs_SOLID, TopAbs_COMPOUND, TopAbs_COMPSOLID,
    TopAbs_WIRE, TopAbs_VERTEX
)
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Extend.DataExchange import read_step_file

from .base import (
    BottomUpFaceIterator, BottomUpEdgeIterator, BoundingBoxMixin,
    EdgeContainerMixin, FaceContainerMixin, ShellContainerMixin, SolidContainerMixin,
    SurfacePropertiesMixin, TriangulatorMixin, VertexContainerMixin,
    VolumePropertiesMixin, WireContainerMixin
)
# Remove direct import to avoid circular dependency
# from .shape import Shape


class Compound(BottomUpFaceIterator, BottomUpEdgeIterator, BoundingBoxMixin,
               EdgeContainerMixin, FaceContainerMixin, ShellContainerMixin, SolidContainerMixin,
               SurfacePropertiesMixin, TriangulatorMixin, VertexContainerMixin,
               VolumePropertiesMixin, WireContainerMixin):
    """
    A compound representing a collection of shapes.

    This class wraps an OCC TopoDS_Compound and provides methods for
    working with collections of shapes as a single entity.
    """

    def __init__(self, topods_compound):
        """
        Initialize a Compound from an OCC compound.

        Args:
            topods_compound: OCC TopoDS_Compound or TopoDS_CompSolid
        """
        if not isinstance(topods_compound, (TopoDS_Compound, TopoDS_CompSolid)):
            raise TypeError("Expected TopoDS_Compound or TopoDS_CompSolid")

        self._shape = topods_compound

    def topods_shape(self):
        """
        Get the underlying OCC shape object.

        Returns:
            OCC TopoDS_Shape
        """
        return self._shape

    def topods_compound(self):
        """
        Get the underlying OCC compound object.

        Returns:
            OCC TopoDS_Compound
        """
        return self._shape

    def cast_to_compound(self):
        """
        Cast this shape to a Compound object.

        Returns:
            Compound object (self)
        """
        return self

    @staticmethod
    def make_from_shapes(shapes):
        """
        Create a compound from a list of shapes.

        Args:
            shapes: List of Shape objects

        Returns:
            Compound object
        """
        # Create a compound using BRep_Builder
        compound = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(compound)

        for shape in shapes:
            builder.Add(compound, shape.topods_shape())

        return Compound(compound)

    @staticmethod
    def load_from_step(filename, verbosity=False):
        """
        Load everything from a STEP file as a single Compound.

        Args:
            filename: STEP filename (string or pathlib.Path)
            verbosity: Whether to print detailed information while loading

        Returns:
            Compound object
        """
        shp = read_step_file(str(filename), as_compound=True, verbosity=verbosity)
        if not isinstance(shp, TopoDS_Compound):
            # If not already a compound, create one containing the shape
            # Use BRep_Builder instead of BRepBuilderAPI_MakeCompound
            compound = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(compound)
            builder.Add(compound, shp)
            shp = compound

        return Compound(shp)

    @staticmethod
    def load_from_occ_native(filename, verbosity=False):
        """
        Load a native OCC .brep file as a compound.

        Args:
            filename: .brep filename (string or pathlib.Path)
            verbosity: Whether to print detailed information while loading

        Returns:
            Compound object
        """
        shape_set = BRepTools_ShapeSet()
        with open(str(filename), 'r') as f:
            shape_set.ReadFromString(f)

        shapes = []
        for i in range(shape_set.NbShapes()):
            shapes.append(shape_set.Shape(i+1))

        # Use lazy import to avoid circular dependency
        from .shape import Shape
        return Compound.make_from_shapes(
            [Shape.pyocc_shape(s) for s in shapes]
        )

    def has_solids(self):
        """
        Check if the compound contains any solids.

        Returns:
            True if the compound has at least one solid
        """
        return self.num_solids() > 0

    def has_shells(self):
        """
        Check if the compound contains any shells.

        Returns:
            True if the compound has at least one shell
        """
        return self.num_shells() > 0

    def has_faces(self):
        """
        Check if the compound contains any faces.

        Returns:
            True if the compound has at least one face
        """
        return self.num_faces() > 0

    def has_edges(self):
        """
        Check if the compound contains any edges.

        Returns:
            True if the compound has at least one edge
        """
        return self.num_edges() > 0

    def bounding_box(self):
        """
        Get the bounding box of the compound.

        This is an alias for box() method from BoundingBoxMixin.

        Returns:
            Box object representing the bounding box
        """
        return self.box()

    def is_homogeneous(self):
        """
        Check if the compound contains only shapes of the same top-level type.

        A compound is homogeneous if it contains only shapes of one type
        at the highest level of the hierarchy (e.g. all solids, all faces, etc.)
        This ignores sub-shapes that are part of the hierarchy.

        Returns:
            True if all shapes are of the same type (all solids, all faces, etc.)
        """
        # Get the compound
        comp = self.topods_compound()

        # Get the top-level shapes in the compound
        # Instead of checking for each shape type in the hierarchy,
        # iterate through the shapes directly in the compound
        from OCC.Core.TopoDS import TopoDS_Iterator

        # Use iterator to get all direct children
        iterator = TopoDS_Iterator(comp)

        # If empty compound, it's homogeneous
        if not iterator.More():
            return True

        # Get the type of the first shape to compare others against
        first_shape = iterator.Value()
        first_shape_type = first_shape.ShapeType()
        iterator.Next()

        # Check if all remaining shapes are of the same type
        while iterator.More():
            current_shape = iterator.Value()
            if current_shape.ShapeType() != first_shape_type:
                return False
            iterator.Next()

        # All shapes are of the same type (or there's only one shape)
        return True

    def __str__(self):
        """String representation of compound."""
        try:
            parts = []

            # Count shapes of each type
            num_solids = self.num_solids()
            num_shells = self.num_shells()
            num_faces = self.num_faces()
            num_wires = self.num_wires()
            num_edges = self.num_edges()
            num_vertices = self.num_vertices()

            # Add non-zero counts to parts
            if num_solids > 0:
                parts.append(f"{num_solids} solids")
            if num_shells > 0:
                parts.append(f"{num_shells} shells")
            if num_faces > 0:
                parts.append(f"{num_faces} faces")
            if num_wires > 0:
                parts.append(f"{num_wires} wires")
            if num_edges > 0:
                parts.append(f"{num_edges} edges")
            if num_vertices > 0:
                parts.append(f"{num_vertices} vertices")

            if parts:
                return f"Compound({', '.join(parts)})"
            else:
                return "Compound(empty)"
        except:
            return "Compound(invalid)"

    def save_to_step(self, filename, verbosity=False):
        """
        Save compound to a STEP file.

        Args:
            filename: STEP filename (string or pathlib.Path)
            verbosity: Whether to print detailed information while saving

        Returns:
            True if successful
        """
        from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
        from OCC.Core.Interface import Interface_Static

        try:
            # Set up STEP writer with AP203 schema (commonly used for CAD)
            step_writer = STEPControl_Writer()
            Interface_Static.SetCVal("write.step.schema", "AP203")

            # Transfer the shape
            status = step_writer.Transfer(self._shape, STEPControl_AsIs)
            if status <= 0:
                if verbosity:
                    logging.error("Error transferring shape to STEP format")
                return False

            # Write to file
            status = step_writer.Write(str(filename))
            success = status == IFSelect_RetDone

            if verbosity:
                if success:
                    logging.info(f"Successfully wrote STEP file: {filename}")
                else:
                    logging.error(f"Failed to write STEP file: {filename}")

            return success

        except Exception as e:
            if verbosity:
                logging.error(f"Error saving to STEP file {filename}: {e}")
            return False

    def fuse(self, other):
        """
        Fuse this compound with another shape.
        
        Args:
            other: Another Shape object
            
        Returns:
            A new Compound representing the union
        """
        # For now, return self as fusion is not implemented
        # This is a placeholder for the interface expected by Workplane
        return self
    
    def clean(self):
        """
        Clean the compound by removing redundant geometry.
        
        Returns:
            A new cleaned Compound
        """
        # For now, return self as cleaning is not implemented
        # This is a placeholder for the interface expected by Workplane
        return self

    def to_shape(self):
        from .shape import Shape
        return Shape.pyocc_shape(self.topods_shape())