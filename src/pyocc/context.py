"""
PyOCC Context Management

This module provides context management for PyOCC operations including:
- Tolerance settings
- Coordinate systems
- Operation contexts
- Error handling
"""

from typing import Optional, Dict, Any, Union, Tuple, List
import numpy as np
from dataclasses import dataclass, field
from contextlib import contextmanager
import logging

# OCC imports
from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Dir, gp_Ax1, gp_Ax2, gp_Trsf, gp_Mat
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus, GeomAbs_BezierSurface, GeomAbs_BSplineSurface
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.Geom import Geom_Plane, Geom_CylindricalSurface, Geom_ConicalSurface, Geom_SphericalSurface, Geom_ToroidalSurface
from OCC.Core.BRepGProp import brepgprop_SurfaceProperties, brepgprop_VolumeProperties
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.StlAPI import StlAPI_Writer
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX, TopAbs_WIRE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_COMPOUND
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepTools import BRepTools_ShapeSet
from OCC.Core.BinTools import BinTools_ShapeSet
from OCC.Core.TopoDS import TopoDS_Shape, TopoDS_Face, TopoDS_Edge, TopoDS_Vertex, TopoDS_Wire, TopoDS_Shell, TopoDS_Solid, TopoDS_Compound


@dataclass
class PyOCCContext:
    """Context for PyOCC operations."""

    # Tolerance settings
    tolerance: float = 1e-6
    angular_tolerance: float = 1e-6
    linear_deflection: float = 0.1
    angular_deflection: float = 0.5

    # Coordinate system
    coordinate_system: str = "right_handed"  # or "left_handed"

    # Operation settings
    enable_validation: bool = True
    enable_mesh_generation: bool = True
    enable_properties_calculation: bool = True

    # Error handling
    raise_on_error: bool = True
    log_errors: bool = True

    # Caching
    enable_caching: bool = True
    cache_size: int = 1000

    # Performance settings
    parallel_processing: bool = False
    max_threads: int = 4

    # Debug settings
    debug_mode: bool = False
    verbose_logging: bool = False

    def __post_init__(self):
        """Validate context settings after initialization."""
        if self.tolerance <= 0:
            raise ValueError("Tolerance must be positive")
        if self.angular_tolerance <= 0:
            raise ValueError("Angular tolerance must be positive")
        if self.linear_deflection <= 0:
            raise ValueError("Linear deflection must be positive")
        if self.angular_deflection <= 0:
            raise ValueError("Angular deflection must be positive")
        if self.max_threads <= 0:
            raise ValueError("Max threads must be positive")


class PyOCCContextManager:
    """Manages PyOCC operation contexts."""

    def __init__(self):
        self._default_context = PyOCCContext()
        self._current_context = self._default_context
        self._context_stack = []
        self._cache = {}
        self._logger = logging.getLogger(__name__)

    @property
    def context(self) -> PyOCCContext:
        """Get the current context."""
        return self._current_context

    @contextmanager
    def context_scope(self, **kwargs):
        """Context manager for temporary context changes."""
        old_context = self._current_context
        new_context = PyOCCContext(**{**self._current_context.__dict__, **kwargs})
        self._current_context = new_context
        try:
            yield new_context
        finally:
            self._current_context = old_context

    def set_context(self, **kwargs):
        """Set context parameters."""
        self._current_context = PyOCCContext(**{**self._current_context.__dict__, **kwargs})

    def push_context(self, **kwargs):
        """Push a new context onto the stack."""
        self._context_stack.append(self._current_context)
        new_context = PyOCCContext(**{**self._current_context.__dict__, **kwargs})
        self._current_context = new_context

    def pop_context(self):
        """Pop the top context from the stack."""
        if self._context_stack:
            self._current_context = self._context_stack.pop()
        else:
            self._current_context = self._default_context

    def get_tolerance(self) -> float:
        """Get the current tolerance setting."""
        return self._current_context.tolerance

    def get_angular_tolerance(self) -> float:
        """Get the current angular tolerance setting."""
        return self._current_context.angular_tolerance

    def get_linear_deflection(self) -> float:
        """Get the current linear deflection setting."""
        return self._current_context.linear_deflection

    def get_angular_deflection(self) -> float:
        """Get the current angular deflection setting."""
        return self._current_context.angular_deflection

    def is_validation_enabled(self) -> bool:
        """Check if validation is enabled."""
        return self._current_context.enable_validation

    def is_mesh_generation_enabled(self) -> bool:
        """Check if mesh generation is enabled."""
        return self._current_context.enable_mesh_generation

    def is_properties_calculation_enabled(self) -> bool:
        """Check if properties calculation is enabled."""
        return self._current_context.enable_properties_calculation

    def should_raise_on_error(self) -> bool:
        """Check if errors should raise exceptions."""
        return self._current_context.raise_on_error

    def should_log_errors(self) -> bool:
        """Check if errors should be logged."""
        return self._current_context.log_errors

    def is_debug_mode(self) -> bool:
        """Check if debug mode is enabled."""
        return self._current_context.debug_mode

    def is_verbose_logging(self) -> bool:
        """Check if verbose logging is enabled."""
        return self._current_context.verbose_logging

    def log_debug(self, message: str):
        """Log a debug message if debug mode is enabled."""
        if self._current_context.debug_mode:
            self._logger.debug(message)

    def log_info(self, message: str):
        """Log an info message."""
        if self._current_context.verbose_logging:
            self._logger.info(message)

    def log_warning(self, message: str):
        """Log a warning message."""
        self._logger.warning(message)

    def log_error(self, message: str, exception: Optional[Exception] = None):
        """Log an error message."""
        if self._current_context.log_errors:
            if exception:
                self._logger.error(f"{message}: {exception}")
            else:
                self._logger.error(message)

    def handle_error(self, message: str, exception: Optional[Exception] = None):
        """Handle an error according to context settings."""
        self.log_error(message, exception)
        if self._current_context.raise_on_error:
            if exception:
                raise exception
            else:
                raise RuntimeError(message)

    def get_cache(self, key: str) -> Optional[Any]:
        """Get a value from the cache."""
        if not self._current_context.enable_caching:
            return None
        return self._cache.get(key)

    def set_cache(self, key: str, value: Any):
        """Set a value in the cache."""
        if not self._current_context.enable_caching:
            return

        # Implement simple LRU cache
        if len(self._cache) >= self._current_context.cache_size:
            # Remove oldest entry (simple implementation)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[key] = value

    def clear_cache(self):
        """Clear the cache."""
        self._cache.clear()

    def validate_shape(self, shape: TopoDS_Shape) -> bool:
        """Validate a shape using the current context settings."""
        if not self._current_context.enable_validation:
            return True

        try:
            analyzer = BRepCheck_Analyzer(shape)
            return analyzer.IsValid()
        except Exception as e:
            self.handle_error("Shape validation failed", e)
            return False

    def calculate_surface_properties(self, face: TopoDS_Face) -> Dict[str, Any]:
        """Calculate surface properties using the current context."""
        if not self._current_context.enable_properties_calculation:
            return {}
        
        try:
            props = GProp_GProps()
            brepgprop_SurfaceProperties(face, props)
            
            return {
                "area": props.Mass(),
                "center_of_mass": (
                    props.CentreOfMass().X(),
                    props.CentreOfMass().Y(),
                    props.CentreOfMass().Z(),
                ),
                "moment_of_inertia": props.MatrixOfInertia(),
            }
        except Exception as e:
            self.handle_error("Surface properties calculation failed", e)
            return {}
    
    def calculate_volume_properties(self, solid: TopoDS_Solid) -> Dict[str, Any]:
        """Calculate volume properties using the current context."""
        if not self._current_context.enable_properties_calculation:
            return {}
        
        try:
            props = GProp_GProps()
            brepgprop_VolumeProperties(solid, props)
            
            return {
                "volume": props.Mass(),
                "center_of_mass": (
                    props.CentreOfMass().X(),
                    props.CentreOfMass().Y(),
                    props.CentreOfMass().Z(),
                ),
                "moment_of_inertia": props.MatrixOfInertia(),
            }
        except Exception as e:
            self.handle_error("Volume properties calculation failed", e)
            return {}

    def generate_mesh(self, shape: TopoDS_Shape) -> bool:
        """Generate mesh for a shape using the current context."""
        if not self._current_context.enable_mesh_generation:
            return False

        try:
            mesh = BRepMesh_IncrementalMesh(
                shape,
                self._current_context.linear_deflection,
                False,
                self._current_context.angular_deflection,
                True,
            )
            return mesh.IsDone()
        except Exception as e:
            self.handle_error("Mesh generation failed", e)
            return False

    def get_surface_type(self, face: TopoDS_Face) -> str:
        """Get the surface type of a face."""
        try:
            surface = BRep_Tool.Surface(face)
            adaptor = BRepAdaptor_Surface(face)
            surface_type = adaptor.GetType()

            type_map = {
                GeomAbs_Plane: "plane",
                GeomAbs_Cylinder: "cylinder",
                GeomAbs_Cone: "cone",
                GeomAbs_Sphere: "sphere",
                GeomAbs_Torus: "torus",
                GeomAbs_BezierSurface: "bezier",
                GeomAbs_BSplineSurface: "bspline",
            }

            return type_map.get(surface_type, "unknown")
        except Exception as e:
            self.handle_error("Surface type detection failed", e)
            return "unknown"

    def project_point_on_surface(
        self, point: Tuple[float, float, float], face: TopoDS_Face
    ) -> Optional[Tuple[float, float, float]]:
        """Project a point onto a surface."""
        try:
            gp_point = gp_Pnt(point[0], point[1], point[2])
            surface = BRep_Tool.Surface(face)
            projector = GeomAPI_ProjectPointOnSurf(gp_point, surface)

            if projector.NbPoints() > 0:
                projected_point = projector.Point(1)
                return (projected_point.X(), projected_point.Y(), projected_point.Z())
            return None
        except Exception as e:
            self.handle_error("Point projection failed", e)
            return None

    def transform_shape(self, shape: TopoDS_Shape, transformation: gp_Trsf) -> TopoDS_Shape:
        """Transform a shape using the current context."""
        try:
            transformer = BRepBuilderAPI_Transform(shape, transformation, False)
            if transformer.IsDone():
                return transformer.Shape()
            else:
                self.handle_error("Shape transformation failed")
                return shape
        except Exception as e:
            self.handle_error("Shape transformation failed", e)
            return shape

    def save_shape_to_stl(self, shape: TopoDS_Shape, filename: str) -> bool:
        """Save a shape to STL format."""
        try:
            writer = StlAPI_Writer()
            writer.Write(shape, filename)
            return True
        except Exception as e:
            self.handle_error(f"Failed to save shape to STL: {filename}", e)
            return False

    def save_shape_to_binary(self, shape: TopoDS_Shape, filename: str) -> bool:
        """Save a shape to binary format."""
        try:
            shape_set = BinTools_ShapeSet()
            shape_set.Add(shape)
            shape_set.Write(filename)
            return True
        except Exception as e:
            self.handle_error(f"Failed to save shape to binary: {filename}", e)
            return False

    def load_shape_from_binary(self, filename: str) -> Optional[TopoDS_Shape]:
        """Load a shape from binary format."""
        try:
            shape_set = BinTools_ShapeSet()
            shape_set.Read(filename)
            if shape_set.NbShapes() > 0:
                return shape_set.Shape(1)
            return None
        except Exception as e:
            self.handle_error(f"Failed to load shape from binary: {filename}", e)
            return None


# Global context manager instance
_context_manager = PyOCCContextManager()


def get_context() -> PyOCCContext:
    """Get the current PyOCC context."""
    return _context_manager.context


def get_context_manager() -> PyOCCContextManager:
    """Get the global context manager."""
    return _context_manager


def set_context(**kwargs):
    """Set context parameters."""
    _context_manager.set_context(**kwargs)


@contextmanager
def context_scope(**kwargs):
    """Context manager for temporary context changes."""
    with _context_manager.context_scope(**kwargs) as context:
        yield context


def push_context(**kwargs):
    """Push a new context onto the stack."""
    _context_manager.push_context(**kwargs)


def pop_context():
    """Pop the top context from the stack."""
    _context_manager.pop_context()


def get_tolerance() -> float:
    """Get the current tolerance setting."""
    return _context_manager.get_tolerance()


def get_angular_tolerance() -> float:
    """Get the current angular tolerance setting."""
    return _context_manager.get_angular_tolerance()


def get_linear_deflection() -> float:
    """Get the current linear deflection setting."""
    return _context_manager.get_linear_deflection()


def get_angular_deflection() -> float:
    """Get the current angular deflection setting."""
    return _context_manager.get_angular_deflection()


def is_validation_enabled() -> bool:
    """Check if validation is enabled."""
    return _context_manager.is_validation_enabled()


def is_mesh_generation_enabled() -> bool:
    """Check if mesh generation is enabled."""
    return _context_manager.is_mesh_generation_enabled()


def is_properties_calculation_enabled() -> bool:
    """Check if properties calculation is enabled."""
    return _context_manager.is_properties_calculation_enabled()


def should_raise_on_error() -> bool:
    """Check if errors should raise exceptions."""
    return _context_manager.should_raise_on_error()


def should_log_errors() -> bool:
    """Check if errors should be logged."""
    return _context_manager.should_log_errors()


def is_debug_mode() -> bool:
    """Check if debug mode is enabled."""
    return _context_manager.is_debug_mode()


def is_verbose_logging() -> bool:
    """Check if verbose logging is enabled."""
    return _context_manager.is_verbose_logging()


def log_debug(message: str):
    """Log a debug message if debug mode is enabled."""
    _context_manager.log_debug(message)


def log_info(message: str):
    """Log an info message."""
    _context_manager.log_info(message)


def log_warning(message: str):
    """Log a warning message."""
    _context_manager.log_warning(message)


def log_error(message: str, exception: Optional[Exception] = None):
    """Log an error message."""
    _context_manager.log_error(message, exception)


def handle_error(message: str, exception: Optional[Exception] = None):
    """Handle an error according to context settings."""
    _context_manager.handle_error(message, exception)


def validate_shape(shape: TopoDS_Shape) -> bool:
    """Validate a shape using the current context settings."""
    return _context_manager.validate_shape(shape)


def calculate_surface_properties(face: TopoDS_Face) -> Dict[str, float]:
    """Calculate surface properties using the current context."""
    return _context_manager.calculate_surface_properties(face)


def calculate_volume_properties(solid: TopoDS_Solid) -> Dict[str, float]:
    """Calculate volume properties using the current context."""
    return _context_manager.calculate_volume_properties(solid)


def generate_mesh(shape: TopoDS_Shape) -> bool:
    """Generate mesh for a shape using the current context."""
    return _context_manager.generate_mesh(shape)


def get_surface_type(face: TopoDS_Face) -> str:
    """Get the surface type of a face."""
    return _context_manager.get_surface_type(face)


def project_point_on_surface(
    point: Tuple[float, float, float], face: TopoDS_Face
) -> Optional[Tuple[float, float, float]]:
    """Project a point onto a surface."""
    return _context_manager.project_point_on_surface(point, face)


def transform_shape(shape: TopoDS_Shape, transformation: gp_Trsf) -> TopoDS_Shape:
    """Transform a shape using the current context."""
    return _context_manager.transform_shape(shape, transformation)


def save_shape_to_stl(shape: TopoDS_Shape, filename: str) -> bool:
    """Save a shape to STL format."""
    return _context_manager.save_shape_to_stl(shape, filename)


def save_shape_to_binary(shape: TopoDS_Shape, filename: str) -> bool:
    """Save a shape to binary format."""
    return _context_manager.save_shape_to_binary(shape, filename)


def load_shape_from_binary(filename: str) -> Optional[TopoDS_Shape]:
    """Load a shape from binary format."""
    return _context_manager.load_shape_from_binary(filename)


# Convenience functions for common operations
def set_tolerance(tolerance: float):
    """Set the tolerance for geometric operations."""
    set_context(tolerance=tolerance)


def set_validation(enabled: bool):
    """Enable or disable shape validation."""
    set_context(enable_validation=enabled)


def set_mesh_generation(enabled: bool):
    """Enable or disable mesh generation."""
    set_context(enable_mesh_generation=enabled)


def set_properties_calculation(enabled: bool):
    """Enable or disable properties calculation."""
    set_context(enable_properties_calculation=enabled)


def set_error_handling(raise_on_error: bool, log_errors: bool = True):
    """Set error handling behavior."""
    set_context(raise_on_error=raise_on_error, log_errors=log_errors)


def set_debug_mode(enabled: bool, verbose: bool = False):
    """Enable or disable debug mode."""
    set_context(debug_mode=enabled, verbose_logging=verbose)


def set_caching(enabled: bool, cache_size: int = 1000):
    """Enable or disable caching."""
    set_context(enable_caching=enabled, cache_size=cache_size)


def set_performance_settings(parallel: bool = False, max_threads: int = 4):
    """Set performance-related settings."""
    set_context(parallel_processing=parallel, max_threads=max_threads)


# Export the main classes and functions
__all__ = [
    "PyOCCContext",
    "PyOCCContextManager",
    "get_context",
    "get_context_manager",
    "set_context",
    "context_scope",
    "push_context",
    "pop_context",
    "get_tolerance",
    "get_angular_tolerance",
    "get_linear_deflection",
    "get_angular_deflection",
    "is_validation_enabled",
    "is_mesh_generation_enabled",
    "is_properties_calculation_enabled",
    "should_raise_on_error",
    "should_log_errors",
    "is_debug_mode",
    "is_verbose_logging",
    "log_debug",
    "log_info",
    "log_warning",
    "log_error",
    "handle_error",
    "validate_shape",
    "calculate_surface_properties",
    "calculate_volume_properties",
    "generate_mesh",
    "get_surface_type",
    "project_point_on_surface",
    "transform_shape",
    "save_shape_to_stl",
    "save_shape_to_binary",
    "load_shape_from_binary",
    "set_tolerance",
    "set_validation",
    "set_mesh_generation",
    "set_properties_calculation",
    "set_error_handling",
    "set_debug_mode",
    "set_caching",
    "set_performance_settings",
]
