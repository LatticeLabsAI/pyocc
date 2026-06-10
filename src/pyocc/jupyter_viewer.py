"""
Jupyter notebook integration for pyocc shapes with WebGL visualization.

This module provides interactive 3D visualization capabilities specifically
designed for Jupyter notebooks using WebGL and modern web technologies.
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union, cast
import json
import base64
import logging
from io import BytesIO

# Check if Jupyter is available
try:
    from IPython.display import display, HTML, Javascript
    from ipywidgets import DOMWidget
    from traitlets import Unicode, Dict as TraitDict, List as TraitList, Float, Bool
    JUPYTER_AVAILABLE = True
except ImportError:
    JUPYTER_AVAILABLE = False

from .display_data import DisplayDataExtractor, DisplayMaterial, create_color_array
from .geometry.geom_utils import to_numpy


class JupyterViewerBase:
    """
    Base class for 3D visualization that works with or without Jupyter.
    
    This class provides the core functionality needed for visualization
    regardless of whether we're in a Jupyter environment.
    """
    
    def __init__(self, width: str = '100%', height: str = '400px'):
        """Initialize the viewer."""
        self.width = width
        self.height = height
        self.display_extractor = DisplayDataExtractor()
        self._shape_counter = 0
        self._selection_callbacks = []
        self._shapes: Dict[str, Dict] = {}
        self._camera_position = [10.0, 10.0, 10.0]
        self._camera_target = [0.0, 0.0, 0.0]
        self._background_color = [0.9, 0.9, 0.9]
        self._show_axes = True
        self._show_grid = True
        self._wireframe_mode = False

    def display_shape(self, shape, color=None, transparency=0.0, material=None) -> str:
        """
        Display a pyocc shape in the viewer.

        Args:
            shape: pyocc shape object
            color: Color specification
            transparency: Transparency value
            material: DisplayMaterial object

        Returns:
            Shape ID for later reference
        """
        if material is None:
            if color is None:
                color = [0.7, 0.7, 0.7]
            color_array = create_color_array(color)
            material = DisplayMaterial(color=color_array, transparency=transparency)

        # Extract mesh data
        vertices, triangles, normals = self.display_extractor.extract_mesh_data(shape)

        # Create shape data for WebGL
        shape_data = {
            'vertices': vertices.tolist(),
            'triangles': triangles.tolist(),
            'normals': normals.tolist(),
            'color': material.color.tolist(),
            'transparency': material.transparency,
            'shininess': material.shininess,
            'type': 'mesh'
        }

        # Add to shapes dict
        shape_id = f"shape_{self._shape_counter}"
        self._shape_counter += 1
        self._shapes[shape_id] = shape_data
        
        return shape_id

    def display_wireframe(self, shape, color=None, thickness=1.0) -> str:
        """
        Display a shape as wireframe.

        Args:
            shape: pyocc shape object
            color: Line color
            thickness: Line thickness

        Returns:
            Shape ID
        """
        if color is None:
            color = [0.0, 0.0, 0.0]

        color_array = create_color_array(color)

        # Extract wireframe data
        points, lines = self.display_extractor.extract_wireframe_data(shape)

        # Create wireframe data for WebGL
        shape_data = {
            'points': points.tolist(),
            'lines': lines.tolist(),
            'color': color_array.tolist(),
            'thickness': thickness,
            'type': 'wireframe'
        }

        shape_id = f"wireframe_{self._shape_counter}"
        self._shape_counter += 1
        self._shapes[shape_id] = shape_data
        
        return shape_id

    def display_points(self, points: np.ndarray, color=None, size=5.0) -> str:
        """
        Display a collection of points.

        Args:
            points: Array of 3D points (Nx3)
            color: Point color
            size: Point size

        Returns:
            Shape ID
        """
        if color is None:
            color = [1.0, 0.0, 0.0]

        color_array = create_color_array(color)

        shape_data = {
            'points': points.tolist(),
            'color': color_array.tolist(),
            'size': size,
            'type': 'points'
        }

        shape_id = f"points_{self._shape_counter}"
        self._shape_counter += 1
        self._shapes[shape_id] = shape_data
        
        return shape_id

    def display_face_colormap(self, solid, values_for_faces: np.ndarray,
                            colormap='viridis', alpha=1.0) -> str:
        """
        Display a solid with faces colored by scalar values.

        Args:
            solid: pyocc solid object
            values_for_faces: Scalar values for each face
            colormap: Colormap name
            alpha: Overall transparency

        Returns:
            Shape ID
        """
        # Extract face data
        faces = self.display_extractor.extract_face_data(solid)

        if len(faces) != len(values_for_faces):
            raise ValueError("Number of values must match number of faces")

        # Normalize values to [0, 1]
        values = np.array(values_for_faces)
        if values.max() > values.min():
            values = (values - values.min()) / (values.max() - values.min())
        else:
            values = np.zeros_like(values)

        # Apply colormap
        colors = self._apply_colormap(values, colormap)

        # Combine all face data with colors
        all_vertices = []
        all_triangles = []
        all_colors = []
        vertex_offset = 0

        for face, color in zip(faces, colors, strict=True):
            all_vertices.extend(face.vertices.tolist())

            # Adjust triangle indices
            face_triangles = face.triangles + vertex_offset
            all_triangles.extend(face_triangles.tolist())

            # Assign color to all vertices of this face
            face_colors = [color] * len(face.vertices)
            all_colors.extend(face_colors)

            vertex_offset += len(face.vertices)

        shape_data = {
            'vertices': all_vertices,
            'triangles': all_triangles,
            'colors': all_colors,
            'transparency': 1.0 - alpha,
            'type': 'colormap'
        }

        shape_id = f"colormap_{self._shape_counter}"
        self._shape_counter += 1
        self._shapes[shape_id] = shape_data
        
        return shape_id

    def display_unit_vectors(self, points: np.ndarray, directions: np.ndarray,
                           length=1.0, color=None) -> str:
        """
        Display unit vectors at specified points.

        Args:
            points: Origin points for vectors (Nx3)
            directions: Direction vectors (Nx3)
            length: Vector length
            color: Vector color

        Returns:
            Shape ID
        """
        if color is None:
            color = [0.0, 1.0, 0.0]

        color_array = create_color_array(color)

        # Normalize directions
        directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)

        # Create line segments
        line_points = []
        lines = []

        for i, (point, direction) in enumerate(zip(points, directions, strict=True)):
            start_idx = len(line_points)
            line_points.append(point.tolist())
            line_points.append((point + direction * length).tolist())
            lines.append([start_idx, start_idx + 1])

        shape_data = {
            'points': line_points,
            'lines': lines,
            'color': color_array.tolist(),
            'thickness': 2.0,
            'type': 'vectors'
        }

        shape_id = f"vectors_{self._shape_counter}"
        self._shape_counter += 1
        self._shapes[shape_id] = shape_data
        
        return shape_id

    def remove_shape(self, shape_id: str) -> None:
        """
        Remove a shape from the display.

        Args:
            shape_id: ID of shape to remove
        """
        if shape_id in self._shapes:
            del self._shapes[shape_id]

    def clear_display(self) -> None:
        """Clear all shapes from the display."""
        self._shapes = {}
        self._shape_counter = 0

    def set_camera_position(self, position: np.ndarray, target: Optional[np.ndarray] = None) -> None:
        """
        Set camera position and target.

        Args:
            position: Camera position
            target: Camera target (optional)
        """
        self._camera_position = position.tolist()
        if target is not None:
            self._camera_target = target.tolist()

    def fit_view(self) -> None:
        """Fit the camera to show all displayed shapes."""
        # Calculate bounding box of all shapes
        all_vertices = []

        for shape_data in self._shapes.values():
            if 'vertices' in shape_data:
                all_vertices.extend(shape_data['vertices'])
            elif 'points' in shape_data:
                all_vertices.extend(shape_data['points'])

        if all_vertices:
            vertices = np.array(all_vertices)
            center = np.mean(vertices, axis=0)
            size = np.max(vertices, axis=0) - np.min(vertices, axis=0)
            max_size = np.max(size)

            # Position camera to show entire scene
            camera_distance = max_size * 2.0
            camera_pos = center + np.array([camera_distance, camera_distance, camera_distance])

            self.set_camera_position(camera_pos, center)

    def set_background_color(self, color) -> None:
        """Set the background color."""
        color_array = create_color_array(color)
        self._background_color = color_array.tolist()

    def enable_wireframe(self) -> None:
        """Enable wireframe mode for all shapes."""
        self._wireframe_mode = True

    def disable_wireframe(self) -> None:
        """Disable wireframe mode."""
        self._wireframe_mode = False

    def show_axes(self, show=True) -> None:
        """Show or hide coordinate axes."""
        self._show_axes = show

    def show_grid(self, show=True) -> None:
        """Show or hide grid."""
        self._show_grid = show

    def on_selection(self, callback) -> None:
        """
        Register a callback for shape selection events.

        Args:
            callback: Function to call when shapes are selected
        """
        self._selection_callbacks.append(callback)

    def _apply_colormap(self, values: np.ndarray, colormap: str) -> List[List[float]]:
        """
        Apply a colormap to scalar values.

        Args:
            values: Normalized values [0, 1]
            colormap: Colormap name

        Returns:
            List of RGB colors
        """
        # Simple colormap implementations
        colormaps = {
            'viridis': self._viridis_colormap,
            'plasma': self._plasma_colormap,
            'jet': self._jet_colormap,
            'hot': self._hot_colormap,
            'cool': self._cool_colormap
        }

        colormap_func = colormaps.get(colormap, self._viridis_colormap)
        return [colormap_func(v) for v in values]

    def _viridis_colormap(self, value: float) -> List[float]:
        """Viridis colormap implementation."""
        # Simplified viridis colormap
        if value < 0.25:
            t = value * 4
            return [0.267004 * (1-t) + 0.282623 * t,
                   0.004874 * (1-t) + 0.140926 * t,
                   0.329415 * (1-t) + 0.457517 * t]
        elif value < 0.5:
            t = (value - 0.25) * 4
            return [0.282623 * (1-t) + 0.253935 * t,
                   0.140926 * (1-t) + 0.265254 * t,
                   0.457517 * (1-t) + 0.574897 * t]
        elif value < 0.75:
            t = (value - 0.5) * 4
            return [0.253935 * (1-t) + 0.206756 * t,
                   0.265254 * (1-t) + 0.371758 * t,
                   0.574897 * (1-t) + 0.553117 * t]
        else:
            t = (value - 0.75) * 4
            return [0.206756 * (1-t) + 0.993248 * t,
                   0.371758 * (1-t) + 0.906157 * t,
                   0.553117 * (1-t) + 0.143936 * t]

    def _plasma_colormap(self, value: float) -> List[float]:
        """Plasma colormap implementation."""
        # Simplified plasma colormap
        r = 0.050383 + value * (0.940015 - 0.050383)
        g = 0.029803 + value * (0.975158 - 0.029803)
        b = 0.527975 + value * (0.131326 - 0.527975)
        return [r, g, b]

    def _jet_colormap(self, value: float) -> List[float]:
        """Jet colormap implementation."""
        if value < 0.25:
            return [0.0, 0.0, 0.5 + 2.0 * value]
        elif value < 0.5:
            return [0.0, 4.0 * (value - 0.25), 1.0]
        elif value < 0.75:
            return [4.0 * (value - 0.5), 1.0, 1.0 - 4.0 * (value - 0.5)]
        else:
            return [1.0, 1.0 - 4.0 * (value - 0.75), 0.0]

    def _hot_colormap(self, value: float) -> List[float]:
        """Hot colormap implementation."""
        if value < 1/3:
            return [3.0 * value, 0.0, 0.0]
        elif value < 2/3:
            return [1.0, 3.0 * (value - 1/3), 0.0]
        else:
            return [1.0, 1.0, 3.0 * (value - 2/3)]

    def _cool_colormap(self, value: float) -> List[float]:
        """Cool colormap implementation."""
        return [value, 1.0 - value, 1.0]


# Define the actual viewer classes based on Jupyter availability
if JUPYTER_AVAILABLE:
    # Define the Jupyter widget class
    class JupyterViewerWidget(DOMWidget, JupyterViewerBase):
        """
        Jupyter widget for 3D visualization using WebGL.
        
        This widget provides interactive 3D visualization in Jupyter notebooks
        with support for shape display, selection, and manipulation.
        """
        # Widget traits
        _model_name = Unicode('JupyterViewerModel').tag(sync=True)
        _model_module = Unicode('pyocc-jupyter').tag(sync=True)
        _model_module_version = Unicode('^0.1.0').tag(sync=True)
        _view_name = Unicode('JupyterViewerView').tag(sync=True)
        _view_module = Unicode('pyocc-jupyter').tag(sync=True)
        _view_module_version = Unicode('^0.1.0').tag(sync=True)
        
        # Widget traits
        shapes = TraitDict({}).tag(sync=True)
        camera_position = TraitList([10.0, 10.0, 10.0]).tag(sync=True)
        camera_target = TraitList([0.0, 0.0, 0.0]).tag(sync=True)
        background_color = TraitList([0.9, 0.9, 0.9]).tag(sync=True)
        width = Unicode('100%').tag(sync=True)
        height = Unicode('400px').tag(sync=True)
        axes_visible = Bool(True).tag(sync=True)
        grid_visible = Bool(True).tag(sync=True)
        wireframe_mode = Bool(False).tag(sync=True)
        
        def __init__(self, width='100%', height='400px', **kwargs):
            """Initialize the Jupyter viewer widget."""
            DOMWidget.__init__(self, **kwargs)
            JupyterViewerBase.__init__(self, width, height)
            self.width = width
            self.height = height
        
        # Override methods to update widget traits
        def display_shape(self, shape, color=None, transparency=0.0, material=None) -> str:
            """Display a shape and update the widget."""
            shape_id = super().display_shape(shape, color, transparency, material)
            self.shapes = self._shapes
            return shape_id
            
        def display_wireframe(self, shape, color=None, thickness=1.0) -> str:
            """Display wireframe and update the widget."""
            shape_id = super().display_wireframe(shape, color, thickness)
            self.shapes = self._shapes
            return shape_id
            
        def display_points(self, points: np.ndarray, color=None, size=5.0) -> str:
            """Display points and update the widget."""
            shape_id = super().display_points(points, color, size)
            self.shapes = self._shapes
            return shape_id
            
        def display_face_colormap(self, solid, values_for_faces: np.ndarray,
                                colormap='viridis', alpha=1.0) -> str:
            """Display face colormap and update the widget."""
            shape_id = super().display_face_colormap(solid, values_for_faces, colormap, alpha)
            self.shapes = self._shapes
            return shape_id
            
        def display_unit_vectors(self, points: np.ndarray, directions: np.ndarray,
                               length=1.0, color=None) -> str:
            """Display unit vectors and update the widget."""
            shape_id = super().display_unit_vectors(points, directions, length, color)
            self.shapes = self._shapes
            return shape_id
            
        def remove_shape(self, shape_id: str) -> None:
            """Remove a shape and update the widget."""
            super().remove_shape(shape_id)
            self.shapes = self._shapes
            
        def clear_display(self) -> None:
            """Clear all shapes and update the widget."""
            super().clear_display()
            self.shapes = {}
            
        def set_camera_position(self, position: np.ndarray, target: Optional[np.ndarray] = None) -> None:
            """Set camera position and update the widget."""
            super().set_camera_position(position, target)
            self.camera_position = self._camera_position
            if target is not None:
                self.camera_target = self._camera_target
                
        def fit_view(self) -> None:
            """Fit view to shapes and update the widget."""
            super().fit_view()
            self.camera_position = self._camera_position
            self.camera_target = self._camera_target
            
        def set_background_color(self, color) -> None:
            """Set background color and update the widget."""
            super().set_background_color(color)
            self.background_color = self._background_color
            
        def enable_wireframe(self) -> None:
            """Enable wireframe mode and update the widget."""
            super().enable_wireframe()
            self.wireframe_mode = True
            
        def disable_wireframe(self) -> None:
            """Disable wireframe mode and update the widget."""
            super().disable_wireframe()
            self.wireframe_mode = False
            
        def show_axes(self, show=True) -> None:
            """Show/hide axes and update the widget."""
            super().show_axes(show)
            self.axes_visible = show
            
        def show_grid(self, show=True) -> None:
            """Show/hide grid and update the widget."""
            super().show_grid(show)
            self.grid_visible = show

    # Create an alias for backward compatibility
    JupyterViewer = JupyterViewerWidget
else:
    # Define a placeholder class when Jupyter is not available
    class JupyterViewer:
        """Placeholder for JupyterViewer when Jupyter is not available."""
        
        def __init__(self, *args, **kwargs):
            """Initialize the placeholder."""
            raise ImportError("Jupyter packages not available. Install ipywidgets and IPython.")

    # Define a placeholder for JupyterViewerWidget as well
    JupyterViewerWidget = JupyterViewer  # type: ignore


def display_shape(shape, **kwargs):
    """
    Convenience function to quickly display a shape in Jupyter.

    Args:
        shape: pyocc shape to display
        **kwargs: Display options

    Returns:
        JupyterViewerWidget instance
    """
    if not JUPYTER_AVAILABLE:
        raise ImportError("Jupyter packages not available. Install ipywidgets and IPython.")
        
    # Create the appropriate viewer class
    viewer = JupyterViewerWidget() if JUPYTER_AVAILABLE else JupyterViewerBase()
    
    # Display the shape
    viewer.display_shape(shape, **kwargs)
    
    # Display the widget if in Jupyter
    if JUPYTER_AVAILABLE:
        display(viewer)
    
    return viewer


def display_shapes(shapes, colors=None, **kwargs):
    """
    Display multiple shapes in a single viewer.

    Args:
        shapes: List of pyocc shapes
        colors: List of colors (optional)
        **kwargs: Display options

    Returns:
        JupyterViewerWidget instance
    """
    if not JUPYTER_AVAILABLE:
        raise ImportError("Jupyter packages not available. Install ipywidgets and IPython.")
        
    # Create the appropriate viewer class
    viewer = JupyterViewerWidget() if JUPYTER_AVAILABLE else JupyterViewerBase()

    # Display each shape
    for i, shape in enumerate(shapes):
        shape_kwargs = dict(kwargs)
        if colors is not None and i < len(colors):
            shape_kwargs['color'] = colors[i]
        viewer.display_shape(shape, **shape_kwargs)

    # Fit view to all shapes
    viewer.fit_view()
    
    # Display the widget if in Jupyter
    if JUPYTER_AVAILABLE:
        display(viewer)
    
    return viewer


# JavaScript code for the widget frontend (would typically be in a separate file)
WIDGET_JS = """
// WebGL-based 3D viewer implementation for Jupyter
// This would contain the Three.js or similar WebGL code
// to render the shapes in the browser
"""

# CSS styles for the widget
WIDGET_CSS = """
.pyocc-viewer {
    border: 1px solid #ccc;
    border-radius: 4px;
}
"""

if JUPYTER_AVAILABLE:
    # Register the widget with Jupyter
    try:
        display(HTML(f"<style>{WIDGET_CSS}</style>"))
        display(Javascript(WIDGET_JS))
    except Exception:
        pass  # Silently fail if not in Jupyter environment
