"""
File I/O operations for pyocc.

This module provides comprehensive file import/export functionality for various
CAD file formats including STEP, IGES, STL, and native OCC formats.
"""
import logging
from pathlib import Path
from typing import List, Union, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .shape import Shape
from .compound import Compound

from OCC.Core.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
from OCC.Core.IGESControl import IGESControl_Reader, IGESControl_Writer
from OCC.Core.StlAPI import StlAPI_Reader, StlAPI_Writer
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Interface import Interface_Static_SetCVal
from OCC.Core.BRepTools import BRepTools_ShapeSet
from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shape
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Extend.DataExchange import read_step_file, read_iges_file


def save_step(shapes: Union['Shape', List['Shape']], filename: Union[str, Path],
              schema: str = "AP203", verbosity: bool = False) -> bool:
    """
    Save shapes to a STEP file.

    Args:
        shapes: Single shape or list of shapes to save
        filename: Output STEP filename
        schema: STEP schema to use ("AP203", "AP214", "AP242")
        verbosity: Whether to print detailed information

    Returns:
        True if successful, False otherwise
    """
    try:
        # Ensure shapes is a list
        if not isinstance(shapes, list):
            shapes = [shapes]

        # Set up STEP writer
        step_writer = STEPControl_Writer()
        Interface_Static_SetCVal("write.step.schema", schema)

        # Transfer all shapes
        for shape in shapes:
            status = step_writer.Transfer(shape.topods_shape(), STEPControl_AsIs)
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


def load_step(filename: Union[str, Path], verbosity: bool = False) -> Optional['Compound']:
    """
    Load shapes from a STEP file.

    Args:
        filename: STEP filename to load
        verbosity: Whether to print detailed information

    Returns:
        Compound containing all loaded shapes, or None if failed
    """
    try:
        from .compound import Compound  # Lazy import to avoid circular dependency

        shp = read_step_file(str(filename), as_compound=True, verbosity=verbosity)
        if shp is None:
            return None

        if not isinstance(shp, TopoDS_Compound):
            # If not already a compound, create one containing the shape
            compound = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(compound)
            builder.Add(compound, shp)
            shp = compound

        return Compound(shp)

    except Exception as e:
        if verbosity:
            logging.error(f"Error loading STEP file {filename}: {e}")
        return None


def save_iges(shapes: Union['Shape', List['Shape']], filename: Union[str, Path],
              verbosity: bool = False) -> bool:
    """
    Save shapes to an IGES file.

    Args:
        shapes: Single shape or list of shapes to save
        filename: Output IGES filename
        verbosity: Whether to print detailed information

    Returns:
        True if successful, False otherwise
    """
    try:
        # Ensure shapes is a list
        if not isinstance(shapes, list):
            shapes = [shapes]

        # Set up IGES writer
        iges_writer = IGESControl_Writer()

        # Transfer all shapes
        for shape in shapes:
            status = iges_writer.AddShape(shape.topods_shape())
            if not status:
                if verbosity:
                    logging.error("Error transferring shape to IGES format")
                return False

        # Compute the model
        iges_writer.ComputeModel()

        # Write to file
        status = iges_writer.Write(str(filename))
        success = status

        if verbosity:
            if success:
                logging.info(f"Successfully wrote IGES file: {filename}")
            else:
                logging.error(f"Failed to write IGES file: {filename}")

        return success

    except Exception as e:
        if verbosity:
            logging.error(f"Error saving to IGES file {filename}: {e}")
        return False


def load_iges(filename: Union[str, Path], verbosity: bool = False) -> Optional['Compound']:
    """
    Load shapes from an IGES file.

    Args:
        filename: IGES filename to load
        verbosity: Whether to print detailed information

    Returns:
        Compound containing all loaded shapes, or None if failed
    """
    try:
        from .compound import Compound  # Lazy import to avoid circular dependency

        shp = read_iges_file(str(filename), verbosity=verbosity)
        if shp is None:
            return None

        if not isinstance(shp, TopoDS_Compound):
            # If not already a compound, create one containing the shape
            compound = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(compound)
            builder.Add(compound, shp)
            shp = compound

        return Compound(shp)

    except Exception as e:
        if verbosity:
            logging.error(f"Error loading IGES file {filename}: {e}")
        return None


def save_stl(shape: 'Shape', filename: Union[str, Path],
             linear_deflection: float = 0.1, angular_deflection: float = 0.1,
             ascii_mode: bool = False, verbosity: bool = False) -> bool:
    """
    Save shape to an STL file (triangle mesh format).

    Args:
        shape: Shape to save
        filename: Output STL filename
        linear_deflection: Linear deflection for mesh generation
        angular_deflection: Angular deflection for mesh generation
        ascii_mode: Whether to use ASCII format (False for binary)
        verbosity: Whether to print detailed information

    Returns:
        True if successful, False otherwise
    """
    try:
        # Generate triangle mesh first
        mesh = BRepMesh_IncrementalMesh(shape.topods_shape(), linear_deflection,
                                       False, angular_deflection)
        mesh.Perform()

        if not mesh.IsDone():
            if verbosity:
                logging.error("Failed to generate mesh for STL export")
            return False

        # Set up STL writer
        stl_writer = StlAPI_Writer()
        stl_writer.SetASCIIMode(ascii_mode)

        # Write to file
        success = stl_writer.Write(shape.topods_shape(), str(filename))

        if verbosity:
            if success:
                logging.info(f"Successfully wrote STL file: {filename}")
            else:
                logging.error(f"Failed to write STL file: {filename}")

        return success

    except Exception as e:
        if verbosity:
            logging.error(f"Error saving to STL file {filename}: {e}")
        return False


def load_stl(filename: Union[str, Path], verbosity: bool = False) -> Optional['Shape']:
    """
    Load shape from an STL file.

    Args:
        filename: STL filename to load
        verbosity: Whether to print detailed information

    Returns:
        Shape object, or None if failed
    """
    try:
        from .shape import Shape  # Lazy import to avoid circular dependency

        # Set up STL reader
        stl_reader = StlAPI_Reader()

        # Create a shape to read into
        shape = TopoDS_Shape()

        # Read the file
        success = stl_reader.Read(shape, str(filename))

        if not success:
            if verbosity:
                logging.error(f"Failed to read STL file: {filename}")
            return None

        if verbosity:
            logging.info(f"Successfully loaded STL file: {filename}")

        return Shape.create_from_topods(shape)

    except Exception as e:
        if verbosity:
            logging.error(f"Error loading STL file {filename}: {e}")
        return None


def save_brep(shapes: Union['Shape', List['Shape']], filename: Union[str, Path],
              verbosity: bool = False) -> bool:
    """
    Save shapes to native OCC .brep format (fast binary format).

    Args:
        shapes: Single shape or list of shapes to save
        filename: Output .brep filename
        verbosity: Whether to print detailed information

    Returns:
        True if successful, False otherwise
    """
    try:
        # Ensure shapes is a list
        if not isinstance(shapes, list):
            shapes = [shapes]

        # Create a compound if multiple shapes
        if len(shapes) == 1:
            target_shape = shapes[0].topods_shape()
        else:
            # Create compound containing all shapes
            compound = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(compound)
            for shape in shapes:
                builder.Add(compound, shape.topods_shape())
            target_shape = compound

        # Use BRepTools to write
        from OCC.Core.BRepTools import breptools_Write
        success = breptools_Write(target_shape, str(filename))

        if verbosity:
            if success:
                logging.info(f"Successfully wrote .brep file: {filename}")
            else:
                logging.error(f"Failed to write .brep file: {filename}")

        return success

    except Exception as e:
        if verbosity:
            logging.error(f"Error saving to .brep file {filename}: {e}")
        return False


def load_brep(filename: Union[str, Path], verbosity: bool = False) -> Optional['Shape']:
    """
    Load shape from native OCC .brep format.

    Args:
        filename: .brep filename to load
        verbosity: Whether to print detailed information

    Returns:
        Shape object, or None if failed
    """
    try:
        from .shape import Shape  # Lazy import to avoid circular dependency

        # Use BRepTools to read
        from OCC.Core.BRepTools import breptools_Read
        from OCC.Core.BRep import BRep_Builder

        shape = TopoDS_Shape()
        builder = BRep_Builder()

        success = breptools_Read(shape, str(filename), builder)

        if not success:
            if verbosity:
                logging.error(f"Failed to read .brep file: {filename}")
            return None

        if verbosity:
            logging.info(f"Successfully loaded .brep file: {filename}")

        return Shape.create_from_topods(shape)

    except Exception as e:
        if verbosity:
            logging.error(f"Error loading .brep file {filename}: {e}")
        return None


# Utility functions for automatic format detection
def save_file(shapes: Union['Shape', List['Shape']], filename: Union[str, Path],
              verbosity: bool = False, **kwargs) -> bool:
    """
    Save shapes to file with automatic format detection based on extension.

    Args:
        shapes: Single shape or list of shapes to save
        filename: Output filename (extension determines format)
        verbosity: Whether to print detailed information
        **kwargs: Additional arguments passed to format-specific save functions

    Returns:
        True if successful, False otherwise
    """
    filename = Path(filename)
    extension = filename.suffix.lower()

    if extension in ['.stp', '.step']:
        return save_step(shapes, filename, verbosity=verbosity, **kwargs)
    elif extension in ['.igs', '.iges']:
        return save_iges(shapes, filename, verbosity=verbosity, **kwargs)
    elif extension == '.stl':
        if isinstance(shapes, list):
            if len(shapes) != 1:
                raise ValueError("STL format supports only single shapes")
            shapes = shapes[0]
        return save_stl(shapes, filename, verbosity=verbosity, **kwargs)
    elif extension == '.brep':
        return save_brep(shapes, filename, verbosity=verbosity, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {extension}")


def load_file(filename: Union[str, Path], verbosity: bool = False) -> Optional['Shape']:
    """
    Load shapes from file with automatic format detection based on extension.

    Args:
        filename: Input filename (extension determines format)
        verbosity: Whether to print detailed information

    Returns:
        Shape or Compound object, or None if failed
    """
    filename = Path(filename)
    extension = filename.suffix.lower()

    if extension in ['.stp', '.step']:
        return load_step(filename, verbosity=verbosity)
    elif extension in ['.igs', '.iges']:
        return load_iges(filename, verbosity=verbosity)
    elif extension == '.stl':
        return load_stl(filename, verbosity=verbosity)
    elif extension == '.brep':
        return load_brep(filename, verbosity=verbosity)
    else:
        raise ValueError(f"Unsupported file format: {extension}")


# Export summary functions for convenience
__all__ = [
    'save_step', 'load_step',
    'save_iges', 'load_iges',
    'save_stl', 'load_stl',
    'save_brep', 'load_brep',
    'save_file', 'load_file'
]
