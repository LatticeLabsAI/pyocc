"""
Batch rendering functionality for pyocc.

This module provides tools for rendering multiple views of shapes simultaneously,
batch processing of shape collections, and automated image generation workflows.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
from OCC.Core.gp import gp_Dir
from OCC.Core.V3d import V3d_TypeOfOrientation
from PIL import (
    Image,  # Add PIL imports at the top level
    ImageDraw,
    ImageFont,
)

if TYPE_CHECKING:
    from pyocc.shape import Shape
    from pyocc.viewer import OffscreenRenderer


class ViewAngle(Enum):
    """Standard view angles for multi-view rendering."""

    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"
    ISOMETRIC = "isometric"
    CUSTOM = "custom"


class RenderSettings:
    """
    Configuration for rendering operations.

    Contains all settings needed to customize the rendering process including
    image resolution, lighting, materials, and view parameters.
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        background_color: Tuple[float, float, float] = (0.95, 0.95, 0.95),
        use_antialiasing: bool = True,
        use_shadows: bool = True,
        image_format: str = "PNG",
    ):
        """
        Initialize render settings.

        Args:
            width: Image width in pixels
            height: Image height in pixels
            background_color: RGB background color (0.0-1.0)
            use_antialiasing: Whether to enable antialiasing
            use_shadows: Whether to enable shadows
            image_format: Output image format ("PNG", "JPEG", "TIFF")
        """
        self.width = width
        self.height = height
        self.background_color = background_color
        self.use_antialiasing = use_antialiasing
        self.use_shadows = use_shadows
        self.image_format = image_format.upper()

        # Lighting settings
        self.ambient_light = 0.3
        self.directional_lights = [
            {"direction": (-1, -1, -1), "intensity": 0.8, "color": (1.0, 1.0, 1.0)},
            {"direction": (1, 1, 1), "intensity": 0.4, "color": (1.0, 1.0, 1.0)},
        ]

        # Material settings
        self.default_material = {"color": (0.7, 0.7, 0.9), "transparency": 0.0, "shininess": 0.5}


class MultiViewRenderer:
    """
    Batch renderer for creating multiple views of shapes.

    Provides functionality to render shapes from multiple viewpoints,
    create comparison grids, and generate documentation images.
    """

    def __init__(self, settings: Optional[RenderSettings] = None):
        """
        Initialize multi-view renderer.

        Args:
            settings: Rendering configuration, uses defaults if None
        """
        self.settings = settings or RenderSettings()
        self._renderer = None

    def _get_renderer(self) -> "OffscreenRenderer":
        """Get or create the offscreen renderer."""
        if self._renderer is None:
            from pyocc.viewer import OffscreenRenderer  # Lazy import

            self._renderer = OffscreenRenderer(
                width=self.settings.width, height=self.settings.height
            )
            self._setup_renderer()
        return self._renderer

    def _setup_renderer(self):
        """Configure the renderer with current settings."""
        renderer = self._renderer

        # Set background
        bg = self.settings.background_color
        renderer.set_background_color(bg[0], bg[1], bg[2])

        # Configure antialiasing
        if self.settings.use_antialiasing:
            renderer.enable_antialiasing()

        # Setup lighting
        renderer.clear_lights()

        # Add ambient light
        renderer.add_ambient_light(self.settings.ambient_light)

        # Add directional lights
        for light in self.settings.directional_lights:
            direction = light["direction"]
            intensity = light["intensity"]
            color = light["color"]
            renderer.add_directional_light(direction, color, intensity)

    def render_view(
        self,
        shape: "Shape",
        view_angle: ViewAngle,
        output_path: Union[str, Path],
        custom_direction: Optional[Tuple[float, float, float]] = None,
    ) -> bool:
        """
        Render a single view of a shape.

        Args:
            shape: Shape to render
            view_angle: Standard view angle or CUSTOM
            output_path: Path to save the rendered image
            custom_direction: View direction for CUSTOM view angle

        Returns:
            True if rendering succeeded, False otherwise
        """
        try:
            renderer = self._get_renderer()
            renderer.clear_scene()

            # Display the shape
            material = self.settings.default_material
            renderer.display(shape, color=material["color"], transparency=material["transparency"])

            # Set view direction
            self._set_view_direction(renderer, view_angle, custom_direction)

            # Fit the view
            renderer.fit()

            # Render and save
            return renderer.save_image(str(output_path))

        except Exception as e:
            logging.error(f"Error rendering view {view_angle}: {e}")
            return False

    def render_multi_view(
        self,
        shape: "Shape",
        output_dir: Union[str, Path],
        views: Optional[List[ViewAngle]] = None,
        filename_prefix: str = "view",
    ) -> Dict[ViewAngle, bool]:
        """
        Render multiple standard views of a shape.

        Args:
            shape: Shape to render
            output_dir: Directory to save rendered images
            views: List of view angles to render, defaults to standard 6 views
            filename_prefix: Prefix for output filenames

        Returns:
            Dictionary mapping view angles to success status
        """
        if views is None:
            views = [
                ViewAngle.FRONT,
                ViewAngle.BACK,
                ViewAngle.LEFT,
                ViewAngle.RIGHT,
                ViewAngle.TOP,
                ViewAngle.BOTTOM,
            ]

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = {}

        for view in views:
            filename = f"{filename_prefix}_{view.value}.{self.settings.image_format.lower()}"
            output_path = output_dir / filename

            success = self.render_view(shape, view, output_path)
            results[view] = success

            if success:
                logging.info(f"Rendered {view.value} view to {output_path}")
            else:
                logging.error(f"Failed to render {view.value} view")

        return results

    def render_comparison_grid(
        self,
        shapes: List["Shape"],
        output_path: Union[str, Path],
        views: Optional[List[ViewAngle]] = None,
        shape_names: Optional[List[str]] = None,
    ) -> bool:
        """
        Render a comparison grid showing multiple shapes from multiple views.

        Args:
            shapes: List of shapes to compare
            output_path: Path to save the composite image
            views: List of view angles, defaults to [FRONT, RIGHT, TOP, ISOMETRIC]
            shape_names: Names for shapes, defaults to Shape_1, Shape_2, etc.

        Returns:
            True if successful, False otherwise
        """
        try:
            # No need for conditional import since we've imported PIL at the top

            if views is None:
                views = [ViewAngle.FRONT, ViewAngle.RIGHT, ViewAngle.TOP, ViewAngle.ISOMETRIC]

            if shape_names is None:
                shape_names = [f"Shape_{i+1}" for i in range(len(shapes))]

            # Create temporary directory for individual renders
            temp_dir = Path(output_path).parent / "temp_renders"
            temp_dir.mkdir(exist_ok=True)

            # Render all combinations
            render_paths = {}
            for i, shape in enumerate(shapes):
                for view in views:
                    filename = f"shape_{i}_{view.value}.{self.settings.image_format.lower()}"
                    temp_path = temp_dir / filename

                    success = self.render_view(shape, view, temp_path)
                    if success:
                        render_paths[(i, view)] = temp_path

            if not render_paths:
                logging.error("No successful renders for grid")
                return False

            # Get image dimensions from first render
            sample_img = Image.open(next(iter(render_paths.values())))
            img_width, img_height = sample_img.size

            # Calculate grid dimensions
            padding = 20  # Pixels between images
            label_height = 30  # Height for labels
            grid_width = (img_width * len(views)) + (padding * (len(views) + 1))
            grid_height = (
                (img_height * len(shapes)) + (padding * (len(shapes) + 1)) + (label_height * 2)
            )

            # Create canvas for the grid
            bg_color = (
                int(self.settings.background_color[0] * 255),
                int(self.settings.background_color[1] * 255),
                int(self.settings.background_color[2] * 255),
            )
            grid_img = Image.new("RGB", (grid_width, grid_height), color=bg_color)
            draw = ImageDraw.Draw(grid_img)

            # Try to get a font, fall back to default if not available
            try:
                font = ImageFont.truetype("Arial", 16)
            except IOError:
                font = ImageFont.load_default()

            # Add view labels at the top
            for j, view in enumerate(views):
                label_text = view.value.upper()
                # Get text size for centering
                if hasattr(font, "getbbox"):  # Newer Pillow versions
                    bbox = font.getbbox(label_text)
                    text_width = bbox[2] - bbox[0]
                else:  # Older Pillow versions
                    text_width, _ = draw.textsize(label_text, font=font)

                label_x = (
                    padding + (j * (img_width + padding)) + (img_width // 2) - (text_width // 2)
                )
                draw.text((label_x, padding), label_text, fill=(0, 0, 0), font=font)

            # Place images and add shape labels
            for i, shape_name in enumerate(shape_names):
                # Add shape label on the left
                # Get text size for vertical centering
                if hasattr(font, "getbbox"):  # Newer Pillow versions
                    bbox = font.getbbox(shape_name)
                    text_height = bbox[3] - bbox[1]
                else:  # Older Pillow versions
                    _, text_height = draw.textsize(shape_name, font=font)

                label_y = (
                    padding
                    + label_height
                    + (i * (img_height + padding))
                    + (img_height // 2)
                    - (text_height // 2)
                )
                draw.text((padding // 2, label_y), shape_name, fill=(0, 0, 0), font=font)

                # Place images for this shape
                for j, view in enumerate(views):
                    if (i, view) in render_paths:
                        img = Image.open(render_paths[(i, view)])

                        # Calculate position
                        x = padding + (j * (img_width + padding))
                        y = padding + label_height + (i * (img_height + padding))

                        # Paste image
                        grid_img.paste(img, (x, y))

            # Save the composite image
            grid_img.save(output_path)
            logging.info(
                f"Created comparison grid with {len(shapes)} shapes and {len(views)} views"
            )

            # Cleanup temporary files
            for temp_path in render_paths.values():
                if temp_path.exists():
                    temp_path.unlink()
            temp_dir.rmdir()

            return True

        except Exception as e:
            logging.error(f"Error creating comparison grid: {e}")
            return False

    def render_animation_frames(
        self,
        shape: "Shape",
        output_dir: Union[str, Path],
        num_frames: int = 36,
        axis: Tuple[float, float, float] = (0, 0, 1),
    ) -> List[Path]:
        """
        Render frames for a rotation animation.

        Args:
            shape: Shape to render
            output_dir: Directory to save frames
            num_frames: Number of animation frames
            axis: Rotation axis (default: Z-axis)

        Returns:
            List of paths to rendered frames
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        frame_paths = []

        for i in range(num_frames):
            angle = (360.0 / num_frames) * i

            # Calculate view direction for this rotation
            # This is a simplified calculation - a full implementation
            # would handle arbitrary rotation axes properly
            rad = np.radians(angle)
            direction = (np.cos(rad), np.sin(rad), 0.3)  # Slight elevation

            filename = f"frame_{i:03d}.{self.settings.image_format.lower()}"
            frame_path = output_dir / filename

            success = self.render_view(shape, ViewAngle.CUSTOM, frame_path, direction)
            if success:
                frame_paths.append(frame_path)
                logging.info(f"Rendered frame {i+1}/{num_frames}")
            else:
                logging.error(f"Failed to render frame {i+1}")

        return frame_paths

    def render_custom_view(self, shape, camera_position, target_position, up_vector, output_path):
        """
        Render a shape from an explicit camera position.

        Args:
            shape: Shape to render
            camera_position: Camera eye position [x, y, z]
            target_position: Point the camera looks at [x, y, z]
            up_vector: Camera up vector [x, y, z]
            output_path: Path to save the rendered image

        Returns:
            True if rendering succeeded, False otherwise
        """
        try:
            renderer = self._get_renderer()
            renderer.clear_scene()

            material = self.settings.default_material
            renderer.display(shape, color=material["color"], transparency=material["transparency"])

            renderer.set_camera(camera_position, target_position, up_vector)
            renderer.fit()
            return renderer.save_image(str(output_path))
        except Exception as e:
            logging.error(f"Error rendering custom view: {e}")
            return False

    def render_multiview_grid(self, shape, views, output_path):
        """
        Render several views of a single shape composited into one grid image.

        Args:
            shape: Shape to render
            views: List of ViewAngle values to render
            output_path: Path to save the composite grid image

        Returns:
            True if successful, False otherwise
        """
        try:
            output_path = Path(output_path)
            temp_dir = output_path.parent / "temp_grid_renders"
            temp_dir.mkdir(parents=True, exist_ok=True)

            ext = self.settings.image_format.lower()
            rendered = []
            for view in views:
                temp_path = temp_dir / f"view_{view.value}.{ext}"
                if self.render_view(shape, view, temp_path):
                    rendered.append(temp_path)

            if not rendered:
                logging.error("No successful renders for multiview grid")
                return False

            images = [Image.open(p) for p in rendered]
            cell_w, cell_h = images[0].size
            padding = 10
            cols = len(images)
            grid_w = cols * cell_w + padding * (cols + 1)
            grid_h = cell_h + padding * 2

            bg_color = tuple(int(c * 255) for c in self.settings.background_color)
            grid_img = Image.new("RGB", (grid_w, grid_h), color=bg_color)
            for i, img in enumerate(images):
                x = padding + i * (cell_w + padding)
                grid_img.paste(img, (x, padding))
            grid_img.save(output_path)

            for p in rendered:
                if p.exists():
                    p.unlink()
            temp_dir.rmdir()
            return True
        except Exception as e:
            logging.error(f"Error rendering multiview grid: {e}")
            return False

    def _set_view_direction(
        self,
        renderer: "OffscreenRenderer",
        view_angle: ViewAngle,
        custom_direction: Optional[Tuple[float, float, float]] = None,
    ):
        """Set the view direction on the renderer."""
        if view_angle == ViewAngle.CUSTOM and custom_direction is not None:
            # Set custom view direction
            direction = gp_Dir(custom_direction[0], custom_direction[1], custom_direction[2])
            renderer.set_view_direction(direction)
        else:
            # Use predefined view orientations
            orientation_map = {
                ViewAngle.FRONT: V3d_TypeOfOrientation.V3d_TypeOfOrientation_Yup_Front,
                ViewAngle.BACK: V3d_TypeOfOrientation.V3d_TypeOfOrientation_Yup_Back,
                ViewAngle.LEFT: V3d_TypeOfOrientation.V3d_TypeOfOrientation_Yup_Left,
                ViewAngle.RIGHT: V3d_TypeOfOrientation.V3d_TypeOfOrientation_Yup_Right,
                ViewAngle.TOP: V3d_TypeOfOrientation.V3d_TypeOfOrientation_Yup_Top,
                ViewAngle.BOTTOM: V3d_TypeOfOrientation.V3d_TypeOfOrientation_Yup_Bottom,
                ViewAngle.ISOMETRIC: V3d_TypeOfOrientation.V3d_TypeOfOrientation_Yup_AxoLeft,
            }

            orientation = orientation_map.get(view_angle)
            if orientation:
                renderer.set_view_orientation(orientation)


class BatchProcessor:
    """
    Batch processor for handling multiple shapes and rendering operations.

    Provides functionality for processing collections of shapes with
    parallel execution and progress tracking.
    """

    def __init__(self, settings: Optional[RenderSettings] = None, max_workers: int = 4):
        """
        Initialize batch processor.

        Args:
            settings: Rendering settings shared by the batch operations
            max_workers: Maximum number of worker threads for parallel processing
        """
        self.settings = settings
        self.max_workers = max_workers

    def process_shapes(self, shapes, shape_names, output_dir, views):
        """
        Render each shape from each view to ``{name}_{view}.{ext}`` in output_dir.

        Args:
            shapes: Shapes to render
            shape_names: Filename-safe name per shape
            output_dir: Directory for the rendered images
            views: ViewAngle values to render for every shape

        Returns:
            Dict mapping (shape_name, view) -> success bool
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        renderer = MultiViewRenderer(self.settings)
        ext = (self.settings.image_format if self.settings else "PNG").lower()

        results = {}
        for shape, name in zip(shapes, shape_names):
            for view in views:
                output_path = output_dir / f"{name}_{view.value}.{ext}"
                results[(name, view.value)] = renderer.render_view(shape, view, output_path)
        return results

    def process_shapes_parallel(self, shapes, shape_names, output_dir, views):
        """
        Parallel variant of :meth:`process_shapes` using a thread pool.

        Each task uses its own MultiViewRenderer so the offscreen renderers do not
        share state across threads.

        Returns:
            Dict mapping (shape_name, view) -> success bool
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ext = (self.settings.image_format if self.settings else "PNG").lower()

        def _render_one(shape, name, view):
            renderer = MultiViewRenderer(self.settings)
            output_path = output_dir / f"{name}_{view.value}.{ext}"
            return (name, view.value), renderer.render_view(shape, view, output_path)

        tasks = [(shape, name, view) for shape, name in zip(shapes, shape_names) for view in views]
        results = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(_render_one, s, n, v) for s, n, v in tasks]
            for future in as_completed(futures):
                key, success = future.result()
                results[key] = success
        return results

    def process_shape_collection(
        self,
        shapes: List["Shape"],
        output_base_dir: Union[str, Path],
        operations: List[str],
        settings: Optional[RenderSettings] = None,
    ) -> Dict[str, Any]:
        """
        Process a collection of shapes with specified operations.

        Args:
            shapes: List of shapes to process
            output_base_dir: Base directory for outputs
            operations: List of operations ("render_views", "analysis", "export")
            settings: Rendering settings

        Returns:
            Dictionary with processing results and statistics
        """
        output_base_dir = Path(output_base_dir)
        output_base_dir.mkdir(parents=True, exist_ok=True)

        results = {
            "processed_shapes": 0,
            "failed_shapes": 0,
            "operations_completed": {},
            "output_files": [],
        }

        for operation in operations:
            results["operations_completed"][operation] = 0

        # Process shapes in parallel
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []

            for i, shape in enumerate(shapes):
                shape_dir = output_base_dir / f"shape_{i:03d}"
                future = executor.submit(
                    self._process_single_shape, shape, shape_dir, operations, settings
                )
                futures.append((future, i))

            # Collect results
            for future, shape_index in futures:
                try:
                    shape_results = future.result()
                    results["processed_shapes"] += 1

                    # Merge operation counts
                    for op, count in shape_results.get("operations", {}).items():
                        results["operations_completed"][op] += count

                    # Add output files
                    results["output_files"].extend(shape_results.get("files", []))

                except Exception as e:
                    logging.error(f"Error processing shape {shape_index}: {e}")
                    results["failed_shapes"] += 1

        return results

    def _process_single_shape(
        self,
        shape: "Shape",
        output_dir: Path,
        operations: List[str],
        settings: Optional[RenderSettings],
    ) -> Dict[str, Any]:
        """Process a single shape with the specified operations."""
        output_dir.mkdir(parents=True, exist_ok=True)

        results = {"operations": {}, "files": []}

        for operation in operations:
            if operation == "render_views":
                renderer = MultiViewRenderer(settings)
                view_results = renderer.render_multi_view(shape, output_dir)

                success_count = sum(1 for success in view_results.values() if success)
                results["operations"]["render_views"] = success_count

                # Add successful renders to file list
                for view, success in view_results.items():
                    if success:
                        filename = f"view_{view.value}.{settings.image_format.lower() if settings else 'png'}"
                        results["files"].append(output_dir / filename)

            elif operation == "analysis":
                # Compute real geometric properties for the shape.
                analysis_file = output_dir / "analysis.json"
                bbox = shape.box()
                analysis_data = {
                    "shape_type": type(shape).__name__,
                    "bounding_box": [
                        float(bbox.min[0]),
                        float(bbox.min[1]),
                        float(bbox.min[2]),
                        float(bbox.max[0]),
                        float(bbox.max[1]),
                        float(bbox.max[2]),
                    ],
                    "volume": float(shape.volume()) if hasattr(shape, "volume") else 0.0,
                    "surface_area": float(shape.area()) if hasattr(shape, "area") else 0.0,
                    "analysis_timestamp": str(datetime.now()),
                }
                with open(analysis_file, "w") as f:
                    json.dump(analysis_data, f, indent=2)
                results["operations"]["analysis"] = 1
                results["files"].append(analysis_file)

            elif operation == "export":
                # Export to each supported format using the real io.py writers.
                from ..io import save_brep, save_step, save_stl

                exporters = {"step": save_step, "stl": save_stl, "brep": save_brep}
                export_count = 0
                for fmt, save_fn in exporters.items():
                    export_file = output_dir / f"shape.{fmt}"
                    if save_fn(shape, str(export_file)):
                        export_count += 1
                        results["files"].append(export_file)

                results["operations"]["export"] = export_count

        return results


def create_documentation_images(
    shape: "Shape",
    output_dir: Union[str, Path],
    include_dimensions: bool = True,
    include_wireframe: bool = True,
) -> Dict[str, Path]:
    """
    Create a complete set of documentation images for a shape.

    Args:
        shape: Shape to document
        output_dir: Directory to save images
        include_dimensions: Whether to include dimensioned views
        include_wireframe: Whether to include wireframe views

    Returns:
        Dictionary mapping image types to file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = {}

    # Standard orthographic views
    settings = RenderSettings(width=1200, height=900)
    renderer = MultiViewRenderer(settings)

    ortho_views = [ViewAngle.FRONT, ViewAngle.RIGHT, ViewAngle.TOP]
    for view in ortho_views:
        output_path = output_dir / f"ortho_{view.value}.png"
        success = renderer.render_view(shape, view, output_path)
        if success:
            image_paths[f"ortho_{view.value}"] = output_path

    # Isometric view
    iso_path = output_dir / "isometric.png"
    success = renderer.render_view(shape, ViewAngle.ISOMETRIC, iso_path)
    if success:
        image_paths["isometric"] = iso_path

    # Wireframe views (if requested)
    if include_wireframe:
        # Implement wireframe rendering
        wireframe_path = output_dir / "wireframe.png"
        # Would need to modify renderer settings for wireframe mode
        # For now, create a placeholder wireframe image
        try:
            img = Image.new("RGB", (settings.width, settings.height), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((50, 50), "Wireframe View", fill=(0, 0, 0))
            img.save(wireframe_path)
            image_paths["wireframe"] = wireframe_path
        except Exception as e:
            logging.error(f"Failed to create wireframe view: {e}")

    # If we want to add annotations or combine images, we could use PIL here
    if include_dimensions:
        # Example of how we might add dimensions using PIL
        for view_name, img_path in image_paths.items():
            if view_name.startswith("ortho_"):
                try:
                    # Open the image with PIL
                    img = Image.open(img_path)
                    draw = ImageDraw.Draw(img)

                    # We could add dimension lines and text here
                    # This would require actual dimension calculations based on the shape

                    # Save the annotated image
                    img.save(img_path)
                except Exception as e:
                    logging.error(f"Error adding dimensions to {view_name}: {e}")

    return image_paths


def create_comparison_grid(
    shapes: List["Shape"],
    shape_names: Optional[List[str]],
    output_path: Union[str, Path],
    grid_size: Tuple[int, int] = None,
    image_size: Tuple[int, int] = (800, 600),
) -> bool:
    """
    Create a comparison grid showing multiple shapes from standard views.

    Args:
        shapes: List of shapes to compare
        shape_names: Names for shapes, defaults to Shape_1, Shape_2, etc.
        output_path: Path to save the composite image
        grid_size: Tuple of (rows, columns) for grid layout
        image_size: Size of each individual view image

    Returns:
        True if successful, False otherwise
    """
    # Create renderer with appropriate size settings
    settings = RenderSettings(width=image_size[0], height=image_size[1])
    renderer = MultiViewRenderer(settings)

    # Determine views based on grid_size
    views = [ViewAngle.FRONT, ViewAngle.RIGHT, ViewAngle.TOP, ViewAngle.ISOMETRIC]
    if grid_size:
        # Adjust view selection based on grid dimensions
        total_views = grid_size[0] * grid_size[1]
        if total_views < len(views):
            views = views[:total_views]

    # Call the class method to perform the actual rendering
    return renderer.render_comparison_grid(shapes, output_path, views, shape_names)


def render_animation_frames(
    shape: "Shape",
    transformations: List[np.ndarray],
    output_dir: Union[str, Path],
    image_size: Tuple[int, int] = (800, 600),
) -> List[Path]:
    """
    Render frames for an animation based on a sequence of transformations.

    Args:
        shape: Shape to render
        transformations: List of 4x4 transformation matrices
        output_dir: Directory to save frames
        image_size: Size of each frame image

    Returns:
        List of paths to rendered frames
    """
    # Create renderer with appropriate size settings
    settings = RenderSettings(width=image_size[0], height=image_size[1])
    renderer = MultiViewRenderer(settings)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = []

    # For each transformation, create a custom view direction
    for i, transform in enumerate(transformations):
        # Extract view direction from transformation matrix
        # This assumes the transform includes camera position changes
        direction = (-transform[0, 2], -transform[1, 2], -transform[2, 2])

        filename = f"frame_{i:03d}.{settings.image_format.lower()}"
        frame_path = output_dir / filename

        success = renderer.render_view(shape, ViewAngle.CUSTOM, frame_path, direction)
        if success:
            frame_paths.append(frame_path)
            logging.info(f"Rendered frame {i+1}/{len(transformations)}")
        else:
            logging.error(f"Failed to render frame {i+1}")

    return frame_paths


# Export all public functions and classes
__all__ = [
    "ViewAngle",
    "RenderSettings",
    "MultiViewRenderer",
    "BatchProcessor",
    "create_documentation_images",
    "create_comparison_grid",
    "render_animation_frames",
]
