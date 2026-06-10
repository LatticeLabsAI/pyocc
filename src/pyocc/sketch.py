"""
Sketch class for parametric CAD operations.
"""

from typing import List, Optional, Tuple, Union

from OCC.Core.TopoDS import TopoDS_Shape
from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Dir, gp_Ax3, gp_XY, gp_Ax2d, gp_Pnt2d, gp_Trsf
import numpy as np

from .shape import Shape
from .plane import Plane
from .wire import Wire
from .edge import Edge


class Sketch(Shape):
    """
    A 2D sketch that can be used to create 3D shapes.
    """
    
    def __init__(self, plane: Optional[Plane] = None):
        """
        Initialize a sketch on a plane.
        
        Args:
            plane: The plane to create the sketch on. Defaults to the XY plane.
        """
        # Create an empty shape for the base class
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Compound
        
        compound = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(compound)
        
        super().__init__(compound)
        self.plane = plane or Plane("XY")
        self.edges: List[Edge] = []
        self.wires: List[Wire] = []
        self.constraints = []
        self.coordinate_system = self.plane.to_ax3()
        # Add geometry attribute for compatibility with Workplane
        self.geometry = []
        
    def add_geometry(self, geom):
        """
        Add geometry to the sketch.
        
        Args:
            geom: Geometry object to add
            
        Returns:
            Self for chaining
        """
        self.geometry.append(geom)
        return self
        
    def add_edge(self, edge: Edge) -> "Sketch":
        """
        Add an edge to the sketch.
        
        Args:
            edge: The edge to add
            
        Returns:
            Self for chaining
        """
        self.edges.append(edge)
        return self
        
    def add_wire(self, wire: Wire) -> "Sketch":
        """
        Add a wire to the sketch.
        
        Args:
            wire: The wire to add
            
        Returns:
            Self for chaining
        """
        self.wires.append(wire)
        return self
    
    def add_constraint(self, constraint) -> "Sketch":
        """
        Add a constraint to the sketch.
        
        Args:
            constraint: The constraint to add
            
        Returns:
            Self for chaining
        """
        self.constraints.append(constraint)
        return self
    
    def solve(self) -> bool:
        """
        Solve the sketch constraints.
        
        Returns:
            True if the constraints were successfully solved
        """
        for constraint in self.constraints:
            if not constraint.apply():
                return False
        return True
    
    def to_wire(self) -> Wire:
        """
        Convert the sketch to a wire.
        
        Returns:
            A wire representing the sketch
        """
        if self.wires:
            return self.wires[0]
        elif len(self.edges) > 0:
            wire = Wire.make_from_edges(self.edges)
            if wire is None:
                raise ValueError("Failed to create wire from sketch edges")
            return wire
        else:
            raise ValueError("Sketch has no edges or wires")
            
    def to_face(self):
        """
        Convert the sketch to a face.
        
        Returns:
            A Face object representing the sketch
        """
        from .face import Face
        wire = self.to_wire()
        return Face.make_from_wire(wire)
    
    def line(self, start_point: Tuple[float, float], end_point: Tuple[float, float]) -> "Sketch":
        """
        Add a line to the sketch.
        
        Args:
            start_point: The start point (x, y)
            end_point: The end point (x, y)
            
        Returns:
            Self for chaining
        """
        # Project the 2D points onto the sketch plane
        start_3d = self._project_to_3d(start_point)
        end_3d = self._project_to_3d(end_point)
        
        # Create an edge and add it to the sketch
        edge = Edge.make_line_from_points(start_3d, end_3d)
        self.add_edge(edge)
        return self
    
    def circle(self, center: Tuple[float, float], radius: float) -> "Sketch":
        """
        Add a circle to the sketch.
        
        Args:
            center: The center point (x, y)
            radius: The radius
            
        Returns:
            Self for chaining
        """
        # Project the 2D center point onto the sketch plane
        center_3d = self._project_to_3d(center)
        
        # Create a circle edge and add it to the sketch
        edge = Edge.make_circle(center_3d, radius, self.plane.get_normal())
        if edge is not None:
            self.add_edge(edge)
        return self
    
    def arc(self, center: Tuple[float, float], radius: float, 
            start_angle: float, end_angle: float) -> "Sketch":
        """
        Add an arc to the sketch.
        
        Args:
            center: The center point (x, y)
            radius: The radius
            start_angle: The start angle in radians
            end_angle: The end angle in radians
            
        Returns:
            Self for chaining
        """
        # Project the 2D center point onto the sketch plane
        center_3d = self._project_to_3d(center)
        
        # Calculate start and end points from angles
        start_x = center_3d[0] + radius * np.cos(start_angle)
        start_y = center_3d[1] + radius * np.sin(start_angle)
        start_z = center_3d[2]
        
        end_x = center_3d[0] + radius * np.cos(end_angle)
        end_y = center_3d[1] + radius * np.sin(end_angle)
        end_z = center_3d[2]
        
        # Calculate a point in the middle of the arc
        mid_angle = (start_angle + end_angle) / 2
        mid_x = center_3d[0] + radius * np.cos(mid_angle)
        mid_y = center_3d[1] + radius * np.sin(mid_angle)
        mid_z = center_3d[2]
        
        # Create an arc edge using three points
        start_point = (start_x, start_y, start_z)
        mid_point = (mid_x, mid_y, mid_z)
        end_point = (end_x, end_y, end_z)
        
        edge = Edge.make_arc_of_circle(start_point, mid_point, end_point)
        if edge is not None:
            self.add_edge(edge)
        return self
    
    def rectangle(self, width: float, height: float, 
                  center: Optional[Tuple[float, float]] = None) -> "Sketch":
        """
        Add a rectangle to the sketch.
        
        Args:
            width: The width
            height: The height
            center: The center point (x, y). Defaults to (0, 0).
            
        Returns:
            Self for chaining
        """
        center = center or (0, 0)
        half_width = width / 2
        half_height = height / 2
        
        # Create the rectangle corners
        points = [
            (center[0] - half_width, center[1] - half_height),
            (center[0] + half_width, center[1] - half_height),
            (center[0] + half_width, center[1] + half_height),
            (center[0] - half_width, center[1] + half_height)
        ]
        
        # Create edges connecting the corners
        for i in range(4):
            self.line(points[i], points[(i + 1) % 4])
        
        return self
    
    def _project_to_3d(self, point_2d: Tuple[float, float]) -> Tuple[float, float, float]:
        """
        Project a 2D point onto the sketch plane using the plane's coordinate system.
        
        Args:
            point_2d: The 2D point (x, y) in the sketch's local coordinate system
            
        Returns:
            The 3D point (x, y, z) in global coordinates
        """
        # Create a 2D point in the sketch's coordinate system
        pnt2d = gp_Pnt2d(point_2d[0], point_2d[1])
        
        # Get the coordinate system of the plane
        ax3 = self.coordinate_system
        
        # Calculate the 3D point by transforming along the plane's axes
        x_dir = ax3.XDirection()
        y_dir = ax3.YDirection()
        origin = ax3.Location()
        
        # Compute the 3D point: origin + x*x_dir + y*y_dir
        x_component = gp_Vec(x_dir).Multiplied(point_2d[0])
        y_component = gp_Vec(y_dir).Multiplied(point_2d[1])
        
        # Create the final 3D point
        result_pnt = gp_Pnt(
            origin.X() + x_component.X() + y_component.X(),
            origin.Y() + x_component.Y() + y_component.Y(),
            origin.Z() + x_component.Z() + y_component.Z()
        )
        
        return (result_pnt.X(), result_pnt.Y(), result_pnt.Z()) 