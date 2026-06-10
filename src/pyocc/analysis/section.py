"""
Section analysis functionality for pyocc.

This module provides tools for creating cross-sections of shapes, analyzing
sectional properties, and computing geometric properties of sections.
"""
import numpy as np
from typing import List, Optional, Union, Tuple, TYPE_CHECKING
from enum import Enum

from OCC.Core.gp import gp_Pln, gp_Pnt, gp_Dir, gp_Vec, gp_Ax1, gp_Ax2
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Section
from OCC.Core.TopoDS import TopoDS_Shape, TopoDS_Edge, TopoDS_Wire, TopoDS_Face
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_WIRE, TopAbs_VERTEX
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.GCPnts import GCPnts_AbscissaPoint
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop_LinearProperties, brepgprop_SurfaceProperties
from OCC.Core.Precision import precision_Confusion

if TYPE_CHECKING:
    from pyocc.shape import Shape
    from pyocc.edge import Edge
    from pyocc.wire import Wire
    from pyocc.face import Face


class SectionType(Enum):
    """Types of cross-sections that can be created."""
    PLANAR = "planar"           # Planar cross-section
    CYLINDRICAL = "cylindrical" # Cylindrical cross-section
    SPHERICAL = "spherical"     # Spherical cross-section


class SectionResult:
    """
    Container for section analysis results.

    Holds the geometric results of a cross-sectional analysis including
    the section edges, wires, and computed properties.
    """

    def __init__(self, section_shape: TopoDS_Shape, plane: gp_Pln):
        """
        Initialize section result.

        Args:
            section_shape: The TopoDS shape resulting from the section operation
            plane: The cutting plane used for the section
        """
        self.section_shape = section_shape
        self.plane = plane
        self._edges = None
        self._wires = None
        self._properties = None

    @property
    def edges(self) -> List['Edge']:
        """Get section edges as pyocc Edge objects."""
        if self._edges is None:
            from pyocc.edge import Edge  # Lazy import
            self._edges = []
            explorer = TopExp_Explorer(self.section_shape, TopAbs_EDGE)
            while explorer.More():
                edge = explorer.Current()
                self._edges.append(Edge(edge))
                explorer.Next()
        return self._edges

    @property
    def wires(self) -> List['Wire']:
        """Get section wires as pyocc Wire objects."""
        if self._wires is None:
            from pyocc.wire import Wire  # Lazy import
            self._wires = []
            explorer = TopExp_Explorer(self.section_shape, TopAbs_WIRE)
            while explorer.More():
                wire = explorer.Current()
                self._wires.append(Wire(wire))
                explorer.Next()
        return self._wires

    @property
    def num_edges(self) -> int:
        """Get number of edges in the section."""
        return len(self.edges)

    @property
    def num_wires(self) -> int:
        """Get number of wires in the section."""
        return len(self.wires)

    def total_length(self) -> float:
        """
        Calculate total length of all section edges.

        Returns:
            Total length of the section
        """
        total = 0.0
        for edge in self.edges:
            total += edge.length()
        return total

    def perimeter(self) -> float:
        """
        Calculate perimeter of closed section wires.

        Returns:
            Total perimeter of all closed wires
        """
        total = 0.0
        for wire in self.wires:
            if wire.is_closed():
                total += wire.length()
        return total

    def area(self) -> float:
        """
        Calculate area enclosed by section wires (if they form closed loops).

        Returns:
            Total area enclosed by section wires
        """
        total_area = 0.0

        for wire in self.wires:
            if wire.is_closed():
                try:
                    # Create a face from the wire
                    face_maker = BRepBuilderAPI_MakeFace(wire.topods_shape())
                    if face_maker.IsDone():
                        face = face_maker.Face()

                        # Calculate surface properties
                        props = GProp_GProps()
                        brepgprop_SurfaceProperties(face, props)
                        total_area += props.Mass()

                except Exception:
                    # If face creation fails, skip this wire
                    continue

        return total_area

    def centroid(self) -> Optional[np.ndarray]:
        """
        Calculate centroid of the section.

        Returns:
            3D coordinates of centroid, or None if calculation fails
        """
        try:
            # Calculate linear properties for all edges
            props = GProp_GProps()
            for edge in self.edges:
                brepgprop_LinearProperties(edge.topods_shape(), props)

            if props.Mass() > precision_Confusion():
                center = props.CentreOfMass()
                return np.array([center.X(), center.Y(), center.Z()])

        except Exception:
            pass

        return None

    def bounding_box(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Calculate 2D bounding box of section in plane coordinates.

        Returns:
            Tuple of (min_point, max_point) in plane coordinates, or None
        """
        if not self.edges:
            return None

        # Project all edge points to the section plane
        min_coords = np.array([float('inf'), float('inf')])
        max_coords = np.array([float('-inf'), float('-inf')])

        plane_origin = gp_Pnt(self.plane.Location())
        plane_normal = self.plane.Axis().Direction()
        plane_x_dir = self.plane.XAxis().Direction()
        plane_y_dir = self.plane.YAxis().Direction()

        for edge in self.edges:
            # Sample points along the edge
            curve = BRepAdaptor_Curve(edge.topods_shape())
            first = curve.FirstParameter()
            last = curve.LastParameter()

            # Sample at regular intervals
            for i in range(11):  # 11 points including endpoints
                u = first + (last - first) * i / 10.0
                point = curve.Value(u)

                # Project to plane coordinates
                vec = gp_Vec(plane_origin, point)
                x_coord = vec.Dot(gp_Vec(plane_x_dir))
                y_coord = vec.Dot(gp_Vec(plane_y_dir))

                min_coords[0] = min(min_coords[0], x_coord)
                min_coords[1] = min(min_coords[1], y_coord)
                max_coords[0] = max(max_coords[0], x_coord)
                max_coords[1] = max(max_coords[1], y_coord)

        if min_coords[0] <= max_coords[0] and min_coords[1] <= max_coords[1]:
            return (min_coords, max_coords)

        return None


def create_planar_section(shape: 'Shape', plane_origin: np.ndarray,
                         plane_normal: np.ndarray) -> Optional[SectionResult]:
    """
    Create a planar cross-section of a shape.

    Args:
        shape: Shape to section
        plane_origin: 3D point on the cutting plane
        plane_normal: Normal vector of the cutting plane

    Returns:
        SectionResult object containing the cross-section, or None if failed
    """
    try:
        # Create OCC plane
        origin = gp_Pnt(plane_origin[0], plane_origin[1], plane_origin[2])
        normal = gp_Dir(plane_normal[0], plane_normal[1], plane_normal[2])
        plane = gp_Pln(origin, normal)

        # Create infinite face from plane
        face_maker = BRepBuilderAPI_MakeFace(plane)
        if not face_maker.IsDone():
            return None

        cutting_face = face_maker.Face()

        # Perform section operation
        section_algo = BRepAlgoAPI_Section(shape.topods_shape(), cutting_face)
        section_algo.Build()

        if not section_algo.IsDone() or section_algo.Shape().IsNull():
            return None

        return SectionResult(section_algo.Shape(), plane)

    except Exception:
        return None


def create_multiple_sections(shape: 'Shape', plane_origin: np.ndarray,
                           plane_normal: np.ndarray, spacing: float,
                           count: int, both_directions: bool = False) -> List[SectionResult]:
    """
    Create multiple parallel cross-sections of a shape.

    Args:
        shape: Shape to section
        plane_origin: 3D point on the first cutting plane
        plane_normal: Normal vector of the cutting planes
        spacing: Distance between adjacent planes
        count: Number of sections to create
        both_directions: If True, create sections in both directions from origin

    Returns:
        List of SectionResult objects
    """
    results = []
    normal_vec = plane_normal / np.linalg.norm(plane_normal)

    if both_directions:
        # Create sections centered around the origin
        start_offset = -(count - 1) * spacing / 2.0
        section_count = count
    else:
        # Create sections starting from the origin
        start_offset = 0.0
        section_count = count

    for i in range(section_count):
        offset = start_offset + i * spacing
        section_origin = plane_origin + offset * normal_vec

        result = create_planar_section(shape, section_origin, plane_normal)
        if result is not None:
            results.append(result)

    return results


def analyze_section_properties(section: SectionResult) -> dict:
    """
    Analyze geometric properties of a cross-section.

    Args:
        section: SectionResult to analyze

    Returns:
        Dictionary containing section properties
    """
    properties = {
        'num_edges': section.num_edges,
        'num_wires': section.num_wires,
        'total_length': section.total_length(),
        'perimeter': section.perimeter(),
        'area': section.area(),
        'centroid': section.centroid(),
        'bounding_box': section.bounding_box(),
    }

    # Additional analysis for closed sections
    if section.num_wires > 0:
        closed_wires = [w for w in section.wires if w.is_closed()]
        properties['num_closed_wires'] = len(closed_wires)
        properties['has_holes'] = len(closed_wires) > 1

        if closed_wires:
            # Calculate area moments for structural analysis
            properties.update(_calculate_area_moments(section))

    return properties


def _calculate_area_moments(section: SectionResult) -> dict:
    """
    Calculate area moments of inertia for structural analysis.

    Args:
        section: SectionResult to analyze

    Returns:
        Dictionary with moment calculations
    """
    moments = {
        'moment_of_inertia_x': 0.0,
        'moment_of_inertia_y': 0.0,
        'product_of_inertia': 0.0,
        'section_modulus_x': 0.0,
        'section_modulus_y': 0.0,
    }

    # This is a simplified calculation
    # For precise structural analysis, more sophisticated methods would be needed
    area = section.area()
    bbox = section.bounding_box()

    if area > 0 and bbox is not None:
        min_pt, max_pt = bbox
        width = max_pt[0] - min_pt[0]
        height = max_pt[1] - min_pt[1]

        # Approximate moments for rectangular sections
        # These are simplified calculations
        moments['moment_of_inertia_x'] = area * height**2 / 12.0
        moments['moment_of_inertia_y'] = area * width**2 / 12.0

        if height > 0:
            moments['section_modulus_x'] = moments['moment_of_inertia_x'] / (height / 2.0)
        if width > 0:
            moments['section_modulus_y'] = moments['moment_of_inertia_y'] / (width / 2.0)

    return moments


def find_section_at_point(shape: 'Shape', point: np.ndarray,
                         direction: np.ndarray) -> Optional[SectionResult]:
    """
    Create a cross-section at a specific point with given direction.

    Args:
        shape: Shape to section
        point: 3D point where the section plane passes through
        direction: Direction normal to the section plane

    Returns:
        SectionResult object, or None if failed
    """
    return create_planar_section(shape, point, direction)


def section_along_curve(shape: 'Shape', curve_points: np.ndarray,
                       up_direction: np.ndarray = np.array([0, 0, 1]),
                       num_sections: int = 10) -> List[SectionResult]:
    """
    Create cross-sections along a 3D curve.

    Args:
        shape: Shape to section
        curve_points: Array of 3D points defining the curve (shape: [N, 3])
        up_direction: Up direction for orienting section planes
        num_sections: Number of sections to create along the curve

    Returns:
        List of SectionResult objects
    """
    if len(curve_points) < 2:
        return []

    results = []

    # Create sections at regular intervals along the curve
    indices = np.linspace(0, len(curve_points) - 1, num_sections, dtype=int)

    for i in indices:
        point = curve_points[i]

        # Calculate tangent direction
        if i == 0:
            tangent = curve_points[i + 1] - curve_points[i]
        elif i == len(curve_points) - 1:
            tangent = curve_points[i] - curve_points[i - 1]
        else:
            tangent = curve_points[i + 1] - curve_points[i - 1]

        tangent = tangent / np.linalg.norm(tangent)

        # Create section plane normal to the curve
        result = create_planar_section(shape, point, tangent)
        if result is not None:
            results.append(result)

    return results


# Export all public functions and classes
__all__ = [
    'SectionType',
    'SectionResult',
    'create_planar_section',
    'create_multiple_sections',
    'analyze_section_properties',
    'find_section_at_point',
    'section_along_curve'
]