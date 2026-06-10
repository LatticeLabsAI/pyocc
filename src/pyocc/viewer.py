"""
3D Visualization system for pyocc shapes.

This module provides comprehensive 3D visualization capabilities built on top of
OpenCASCADE's display system. It includes interactive viewers, offscreen rendering,
and various display modes.
"""

from datetime import datetime
from typing import Any, List, Optional, Tuple

import numpy as np
from OCC.Core.AIS import AIS_Line, AIS_Point, AIS_Shaded, AIS_WireFrame
from OCC.Core.Aspect import (
    Aspect_TOL_DASH,
    Aspect_TOL_DOT,
    Aspect_TOL_DOTDASH,
    Aspect_TOL_SOLID,
    Aspect_TOM_BALL,
    Aspect_TOM_O,
    Aspect_TOM_POINT,
    Aspect_TOM_STAR,
    Aspect_TOM_X,
    Aspect_TypeOfLine,
    Aspect_TypeOfMarker,
)
from OCC.Core.Geom import Geom_CartesianPoint, Geom_Line
from OCC.Core.gp import gp_Dir, gp_Pnt
from OCC.Core.Graphic3d import Graphic3d_TOSM_FACET, Graphic3d_TOSM_FRAGMENT, Graphic3d_TOSM_VERTEX
from OCC.Core.Prs3d import Prs3d_LineAspect, Prs3d_PointAspect
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB, Quantity_TypeOfColor
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX
from OCC.Core.TopoDS import (
    TopoDS_Compound,
    TopoDS_Edge,
    TopoDS_Face,
    TopoDS_Shell,
    TopoDS_Solid,
    TopoDS_Vertex,
)
from OCC.Core.V3d import V3d_DirectionalLight
from OCC.Display.OCCViewer import Viewer3d, get_color_from_name
from OCC.Display.SimpleGui import init_display

# Import pyocc shapes
try:
    from pyocc.compound import Compound
    from pyocc.edge import Edge
    from pyocc.face import Face
    from pyocc.geometry import geom_utils
    from pyocc.shell import Shell
    from pyocc.solid import Solid
    from pyocc.vertex import Vertex
except ImportError:
    # Fallback for when pyocc modules aren't available
    pass


class ViewerException(Exception):
    """Exception raised by viewer operations."""

    pass


def _get_quantity_color(color):
    """Convert color to Quantity_Color."""
    assert isinstance(color, (list, tuple))
    assert len(color) == 3
    r, g, b = color
    assert (
        isinstance(r, (float, int)) and isinstance(g, (float, int)) and isinstance(b, (float, int))
    )
    assert isinstance(r, type(g)) and isinstance(r, type(b))
    if isinstance(r, int):
        assert 0 <= r <= 255
        assert 0 <= g <= 255
        assert 0 <= b <= 255
        return Quantity_Color(
            r / 255.0, g / 255.0, b / 255.0, Quantity_TypeOfColor(Quantity_TOC_RGB)
        )
    assert 0.0 <= r <= 1.0
    assert 0.0 <= g <= 1.0
    assert 0.0 <= b <= 1.0
    return Quantity_Color(r, g, b, Quantity_TypeOfColor(Quantity_TOC_RGB))


class _BaseViewer:
    """Base viewer class with common functionality."""

    def __init__(self):
        """Initialize base viewer."""
        self._display: Optional[Any] = None  # Will be set by subclasses

    def _validate_display(self) -> None:
        """Validate that display is properly initialized."""
        if self._display is None:
            raise ViewerException("Display not initialized - viewer setup failed")

    def display(self, shape, update=False, color=None, transparency=0.0):
        """
        Display a shape (must be a Solid, Face, or Edge)

        Args:
            shape: Shape to display (Solid, Face, Edge, etc.)
            update (bool, optional): Whether to update and repaint. Defaults to False.
            color (str or tuple, optional): Color of the shape.
                                            If str, can be 'WHITE', 'BLUE', 'RED', 'GREEN', 'YELLOW',
                                           'CYAN', 'BLACK', or 'ORANGE'. Defaults to None.
            transparency (float, optional): How transparent the shape is. Defaults to 0.0.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter

        # Convert pyocc shapes to TopoDS shapes
        if hasattr(shape, "topods_shape"):
            shape = shape.topods_shape()

        if color and not isinstance(color, (str, tuple)):
            color = "BLACK"
        if isinstance(color, (tuple, list)):
            assert len(color) == 3, "Expected a 3-tuple/list when color is specified as RGB"
            color = Quantity_Color(
                float(color[0]),
                float(color[1]),
                float(color[2]),
                Quantity_TypeOfColor(Quantity_TOC_RGB),
            )
        return self._display.DisplayShape(
            shape, update=update, color=color, transparency=transparency
        )

    def display_text(self, xyz, text, height=None, color=None):
        """
        Display a text

        Args:
            xyz (tuple of floats or 1D np.ndarray of 2 or 3): Coordinate in model space where text would appear
            text (str): Text to display
            height (float, optional): Height of the text font. Defaults to None.
            color (tuple of 3 floats, optional): RGB color. Defaults to None.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        return self._display.DisplayMessage(
            geom_utils.to_gp_pnt(xyz), text, height=height, message_color=color
        )

    def display_points(self, pts, color=None, scale=10, marker="ball"):
        """
        Display a set of points

        Args:
            pts (np.ndarray #points x 3): Points to display
            color (tuple of 3 floats or np.ndarray of size #points x 3 or str, optional): RGB color (can be a single color or per-point colors). Defaults to None.
            scale (float, optional): Scale of the points
            marker (str, optional): Marker type for the point. Must be one of ('point', 'star', 'ball', 'x', 'o'). Defaults to 'ball'.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter

        if color is None:
            color = (0, 0, 0)
        if marker == "point":
            marker_type = Aspect_TypeOfMarker(Aspect_TOM_POINT)
        elif marker == "o":
            marker_type = Aspect_TypeOfMarker(Aspect_TOM_O)
        elif marker == "star":
            marker_type = Aspect_TypeOfMarker(Aspect_TOM_STAR)
        elif marker == "x":
            marker_type = Aspect_TypeOfMarker(Aspect_TOM_X)
        elif marker == "ball":
            marker_type = Aspect_TypeOfMarker(Aspect_TOM_BALL)
        else:
            marker_type = Aspect_TypeOfMarker(Aspect_TOM_POINT)
            print(
                "Unknown marker type {}. Expected one of ('point', 'star', 'ball', 'o', 'x'). Setting to 'point'."
            )
        point_entities = []
        for idx in range(pts.shape[0]):
            if isinstance(color, tuple):
                quantity_color = Quantity_Color(
                    color[0], color[1], color[2], Quantity_TypeOfColor(Quantity_TOC_RGB)
                )
            elif isinstance(color, np.ndarray):
                assert (
                    pts.shape[0] == color.shape[0]
                ), "pts and color must match in size (#points x 3)"
                quantity_color = Quantity_Color(
                    color[idx, 0],
                    color[idx, 1],
                    color[idx, 2],
                    Quantity_TypeOfColor(Quantity_TOC_RGB),
                )
            elif isinstance(color, str):
                quantity_color = get_color_from_name(color)
            p = Geom_CartesianPoint(gp_Pnt(pts[idx, 0], pts[idx, 1], pts[idx, 2]))
            ais_point = AIS_Point(p)
            attr = ais_point.Attributes()
            asp = Prs3d_PointAspect(marker_type, quantity_color, float(scale))
            attr.SetPointAspect(asp)
            ais_point.SetAttributes(attr)
            self._display.Context.Display(ais_point, False)
            point_entities.append(ais_point)
        return point_entities

    def display_lines(
        self,
        origins,
        directions,
        color=None,
        thickness=1,
        style="solid",
    ):
        """
        Display a set of lines

        Args:
            origins (np.ndarray #lines x 3): Starting points of the lines
            directions (np.ndarray #lines x 3): Direction vectors of the lines
            color (tuple of 3 floats or np.ndarray of size #lines x 3 or str, optional): RGB color (can be a single color or per-line colors). Defaults to None.
            thickness (float, optional): Thickness of the lines. Defaults to 1.
            style (str, optional): Style of the line. Must be one of ('solid', 'dash', 'dot', 'dotdash'). Defaults to 'solid'.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter

        if color is None:
            color = (0, 0, 0)
        if style == "solid":
            line_type = Aspect_TypeOfLine(Aspect_TOL_SOLID)
        elif style == "dash":
            line_type = Aspect_TypeOfLine(Aspect_TOL_DASH)
        elif style == "dot":
            line_type = Aspect_TypeOfLine(Aspect_TOL_DOT)
        elif style == "dotdash":
            line_type = Aspect_TypeOfLine(Aspect_TOL_DOTDASH)
        else:
            line_type = Aspect_TypeOfLine(Aspect_TOL_SOLID)
            print(
                "Unknown line style {}. Expected one of ('solid', 'dash', 'dot', 'dotdash'). Setting to 'solid'.".format(
                    style
                )
            )
        line_entities = []
        for idx in range(origins.shape[0]):
            if isinstance(color, tuple):
                quantity_color = Quantity_Color(
                    color[0], color[1], color[2], Quantity_TypeOfColor(Quantity_TOC_RGB)
                )
            elif isinstance(color, np.ndarray):
                assert (
                    origins.shape[0] == color.shape[0]
                ), "origins and color must match in size (#lines x 3)"
                quantity_color = Quantity_Color(
                    color[idx, 0],
                    color[idx, 1],
                    color[idx, 2],
                    Quantity_TypeOfColor(Quantity_TOC_RGB),
                )
            elif isinstance(color, str):
                quantity_color = get_color_from_name(color)
            start_pnt = gp_Pnt(origins[idx, 0], origins[idx, 1], origins[idx, 2])
            gp_Pnt(
                origins[idx, 0] + directions[idx, 0],
                origins[idx, 1] + directions[idx, 1],
                origins[idx, 2] + directions[idx, 2],
            )
            geom_line = Geom_Line(
                start_pnt, gp_Dir(directions[idx, 0], directions[idx, 1], directions[idx, 2])
            )
            ais_line = AIS_Line(geom_line)
            attr = ais_line.Attributes()
            asp = Prs3d_LineAspect(quantity_color, line_type, thickness)
            attr.SetLineAspect(asp)
            ais_line.SetAttributes(attr)
            self._display.Context.Display(ais_line, False)
            line_entities.append(ais_line)
        return line_entities

    def _convert_to_pyocc_types(self, shapes):
        """Convert OCC shapes back to pyocc types."""
        pyocc_shapes = []
        for shape in shapes:
            if isinstance(shape, TopoDS_Vertex):
                pyocc_shapes.append(Vertex(shape))
            elif isinstance(shape, TopoDS_Edge):
                pyocc_shapes.append(Edge(shape))
            elif isinstance(shape, TopoDS_Face):
                pyocc_shapes.append(Face(shape))
            elif isinstance(shape, TopoDS_Solid):
                pyocc_shapes.append(Solid(shape))
            elif isinstance(shape, TopoDS_Shell):
                pyocc_shapes.append(Shell(shape))
            elif isinstance(shape, TopoDS_Compound):
                pyocc_shapes.append(Compound(shape))
            else:
                pyocc_shapes.append(shape)
        return pyocc_shapes

    def selected_shapes(self):
        """
        Get the selected shapes

        Returns:
            list: List of selected shapes
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        shapes = self._display.GetSelectedShapes()
        shapes = self._convert_to_pyocc_types(shapes)
        return shapes

    def clear(self):
        """
        Clear all shapes from the viewer
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.EraseAll()

    def fit(self):
        """
        Fit all shapes in the viewer
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.FitAll()

    def perspective(self):
        """
        Set the viewer to perspective projection
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetPerspectiveProjection()
        self._display.FitAll()

    def orthographic(self):
        """
        Set the viewer to orthographic projection
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetOrthographicProjection()
        self._display.FitAll()

    def wireframe(self):
        """
        Set the viewer to wireframe mode
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.View.SetComputedMode(False)
        self._display.Context.SetDisplayMode(AIS_WireFrame, True)

    def shaded(self):
        """
        Set the viewer to shaded mode
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.View.SetComputedMode(False)
        self._display.Context.SetDisplayMode(AIS_Shaded, True)

    def save_image(self, filename=None):
        """
        Save an image of the current view

        Args:
            filename (str, optional): Name of the file to save. Defaults to None.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        if filename is None:
            now = datetime.now()
            current_time = str(now)
            filename = current_time + ".png"
        self._display.View.Dump(str(filename))

    def use_rasterization(self):
        """
        Use rasterization for rendering
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetRasterizationMode()

    def use_raytracing(self, depth=3):
        """
        Use raytracing for rendering

        Args:
            depth (int, optional): Depth of raytracing. Defaults to 3.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetRaytracingMode(depth=depth)

    def show_axes(self):
        """
        Show the axes in the viewer
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.display_triedron()

    def hide_axes(self):
        """
        Hide the axes in the viewer
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.hide_triedron()

    def enable_antialiasing(self):
        """
        Enable antialiasing
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.EnableAntiAliasing()

    def disable_antialiasing(self):
        """
        Disable antialiasing
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.DisableAntiAliasing()

    def set_background_color(self, top_color, bottom_color):
        """
        Set the background color

        Args:
            top_color (tuple): RGB color for the top of the background
            bottom_color (tuple): RGB color for the bottom of the background
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        assert isinstance(top_color, (tuple, list))
        assert isinstance(bottom_color, (tuple, list))
        self._display.set_bg_gradient_color(top_color, bottom_color)

    def show_face_boundary(self):
        """
        Show face boundaries
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.default_drawer.SetFaceBoundaryDraw(True)

    def hide_face_boundary(self):
        """
        Hide face boundaries
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.default_drawer.SetFaceBoundaryDraw(False)

    def set_size(self, width, height):
        """
        Set the size of the viewer window

        Args:
            width (int): Width of the window
            height (int): Height of the window
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetSize(width, height)

    def use_gouraud_shading(self):
        """
        Use Gouraud shading
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.View.SetShadingModel(Graphic3d_TOSM_VERTEX)

    def use_flat_shading(self):
        """
        Use flat shading
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.View.SetShadingModel(Graphic3d_TOSM_FACET)

    def use_phong_shading(self):
        """
        Use Phong shading
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.View.SetShadingModel(Graphic3d_TOSM_FRAGMENT)

    def add_directional_light(self, direction, color, intensity=500.0):
        """
        Add a directional light to the scene

        Args:
            direction (tuple): Direction of the light (x, y, z)
            color (tuple): RGB color of the light
            intensity (float, optional): Intensity of the light. Defaults to 500.0.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        gp_direction = gp_Dir(*direction)
        dir_light = V3d_DirectionalLight(gp_direction)
        quantity_color = _get_quantity_color(color)
        dir_light.SetColor(quantity_color)
        dir_light.SetEnabled(True)
        dir_light.SetIntensity(intensity)
        self._display.Viewer.AddLight(dir_light)
        self._display.Viewer.SetLightOn()

    def add_ambient_light(self, intensity=0.3):
        """
        Add an ambient light to the scene.

        Args:
            intensity (float, optional): Light intensity. Defaults to 0.3.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        from OCC.Core.V3d import V3d_AmbientLight

        ambient = V3d_AmbientLight()
        ambient.SetIntensity(intensity)
        self._display.Viewer.AddLight(ambient)
        self._display.Viewer.SetLightOn()

    def clear_lights(self):
        """Turn off all currently active lights in the scene."""
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.Viewer.SetLightOff()

    def clear_scene(self):
        """Erase all displayed shapes from the scene."""
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.EraseAll()

    def set_view_direction(self, direction):
        """
        Set the camera projection direction.

        Args:
            direction (gp_Dir): Direction the camera looks along.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.View.SetProj(direction.X(), direction.Y(), direction.Z())

    def set_view_orientation(self, orientation):
        """
        Set a standard view orientation.

        Args:
            orientation (V3d_TypeOfOrientation): A predefined orientation.
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.View.SetProj(orientation)

    def set_camera(self, eye, target, up):
        """
        Position the camera explicitly.

        Args:
            eye: Camera position [x, y, z].
            target: Point the camera looks at [x, y, z].
            up: Camera up vector [x, y, z].
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        view = self._display.View
        view.SetEye(float(eye[0]), float(eye[1]), float(eye[2]))
        view.SetAt(float(target[0]), float(target[1]), float(target[2]))
        view.SetUp(float(up[0]), float(up[1]), float(up[2]))


class Viewer(_BaseViewer):
    """
    Interactive viewer for topological entities
    """

    def __init__(
        self,
        backend: Optional[str] = None,
        size: Optional[Tuple[int, int]] = (1024, 768),
        axes: Optional[bool] = True,
        background_gradient_color1: Optional[List[int]] = [206, 215, 222],
        background_gradient_color2: Optional[List[int]] = [128, 128, 128],
    ):
        """
        Construct the Viewer

        Args:
            backend (str, optional): Backend use to create the viewer. Must be one of wx, pyqt4, pyqt5 or pyside. Defaults to None.
            size (Optional[Tuple[int, int]], optional): Size of the viewer window. Defaults to (1024, 768).
            axes (Optional[bool], optional): Show arrows for coordinate axes. Defaults to True.
            background_gradient_color1 (Optional[List[int]], optional): Background color at the top. Defaults to [206, 215, 222].
            background_gradient_color2 (Optional[List[int]], optional): Background color at the bottom. Defaults to [128, 128, 128].
        """
        super().__init__()
        try:
            (
                self._display,
                self._start_display,
                self._add_menu,
                self._add_function_to_menu,
            ) = init_display(
                backend_str=backend,
                size=size,
                display_triedron=axes,
                background_gradient_color1=background_gradient_color1,
                background_gradient_color2=background_gradient_color2,
            )
        except Exception as e:
            raise ViewerException(f"Failed to initialize display backend: {e}")

        if self._display is None:
            raise ViewerException(
                "Display initialization returned None - required display backend libraries may be missing"
            )
        if self._start_display is None:
            raise ViewerException("Start display function is None - display initialization failed")

    def on_select(self, callback):
        """
        Callback to execute when a selection is made

        Args:
            callback (function): Called when a selection is made. Must have signature:
                                 def callback(selected_shapes, mouse_x, mouse_y)
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter

        def wrapped_callback(selected_shapes, x, y):
            selected_shapes = self._convert_to_pyocc_types(selected_shapes)
            return callback(selected_shapes, x, y)

        self._display.register_select_callback(wrapped_callback)

    def show(self):
        """
        Show the viewer
        """
        if self._start_display is None:
            raise ViewerException("Start display function not initialized")
        self._start_display()

    def add_menu(self, name):
        """
        Add a menu to the viewer

        Args:
            name (str): Name of the menu

        Returns:
            Menu: The created menu
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        return self._display.add_menu(name)

    def add_submenu(self, menu, callback):
        """
        Add a submenu to a menu

        Args:
            menu: The menu to add the submenu to
            callback (function): Callback function for the submenu

        Returns:
            Submenu: The created submenu
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        return self._display.add_function_to_menu(menu, callback)

    def exit(self):
        """
        Exit the viewer
        """
        if self._start_display is not None:
            self._start_display.ExitMainLoop()

    def selection_mode_vertex(self):
        """
        Set selection mode to vertex
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetSelectionMode(TopAbs_VERTEX)

    def selection_mode_edge(self):
        """
        Set selection mode to edge
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetSelectionMode(TopAbs_EDGE)

    def selection_mode_face(self):
        """
        Set selection mode to face
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetSelectionMode(TopAbs_FACE)

    def selection_mode_shell(self):
        """
        Set selection mode to shell
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetSelectionMode(TopAbs_SHELL)

    def selection_mode_solid(self):
        """
        Set selection mode to solid
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetSelectionMode(TopAbs_SOLID)

    def selection_mode_none(self):
        """
        Set selection mode to none (shape)
        """
        self._validate_display()
        assert self._display is not None  # Type guard for linter
        self._display.SetSelectionModeShape()


class OffscreenRenderer(_BaseViewer):
    """
    Offscreen renderer that doesn't create a window. Useful for batch rendering.
    """

    def __init__(
        self,
        size: Optional[Tuple[int, int]] = (1024, 768),
        axes: Optional[bool] = True,
        background_top_color: Optional[List[int]] = [206, 215, 222],
        background_bottom_color: Optional[List[int]] = [128, 128, 128],
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        """
        Construct the OffscreenRenderer

        Args:
            size (Optional[Tuple[int, int]], optional): Size of the viewer window. Defaults to (1024, 768).
            axes (Optional[bool]], optional): Show arrows for coordinate axes. Defaults to True.
            background_top_color (Optional[List[int]], optional): Background color at the top. Defaults to [206, 215, 222].
            background_bottom_color (Optional[List[int]], optional): Background color at the bottom. Defaults to [128, 128, 128].
            width (Optional[int], optional): Render width in pixels; overrides size[0] when given.
            height (Optional[int], optional): Render height in pixels; overrides size[1] when given.
        """
        super().__init__()

        # Allow width/height to be supplied instead of (or alongside) the size tuple.
        if width is not None or height is not None:
            base = size if size is not None else (1024, 768)
            size = (
                width if width is not None else base[0],
                height if height is not None else base[1],
            )
        try:
            self._display = Viewer3d()
            self._display.Create()
        except Exception as e:
            raise ViewerException(f"Failed to create offscreen display: {e}")

        if self._display is None:
            raise ViewerException("Offscreen display creation failed")

        if size is None:
            raise ViewerException("Size parameter cannot be None")

        if axes:
            self.show_axes()
        else:
            self.hide_axes()
        self.set_size(size[0], size[1])
        self.set_background_color(background_top_color, background_bottom_color)
        self.shaded()


# Convenience functions
def create_viewer(interactive=True, **kwargs):
    """
    Create a viewer instance

    Args:
        interactive (bool): If True, creates an interactive viewer. If False, creates an offscreen renderer.
        **kwargs: Additional arguments passed to the viewer constructor

    Returns:
        Viewer or OffscreenRenderer: The created viewer instance
    """
    if interactive:
        return Viewer(**kwargs)
    else:
        return OffscreenRenderer(**kwargs)


def display_shape(shape, **kwargs):
    """
    Quick function to display a shape

    Args:
        shape: The shape to display
        **kwargs: Additional arguments passed to the viewer

    Returns:
        Viewer: The viewer instance
    """
    viewer = create_viewer(**kwargs)
    viewer.display(shape)
    viewer.fit()
    return viewer
