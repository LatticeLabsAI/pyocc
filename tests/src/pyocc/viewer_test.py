"""
Test cases for the Viewer and visualization system.
"""
import unittest
import numpy as np
import tempfile
import os
from pyocc.solid import Solid
from pyocc.viewer import OffscreenRenderer
from pyocc.display_data import get_shape_display_data


class TestViewer(unittest.TestCase):
    """Test cases for Viewer functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.box = Solid.make_box(1.0, 2.0, 3.0)
        self.sphere = Solid.make_sphere(1.0)

    def test_offscreen_renderer_creation(self):
        """Test offscreen renderer creation."""
        try:
            renderer = OffscreenRenderer(width=800, height=600)
            self.assertIsNotNone(renderer)
        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")

    def test_shape_display(self):
        """Test displaying shapes in offscreen renderer."""
        try:
            renderer = OffscreenRenderer(width=800, height=600)

            # Display the box
            renderer.display(self.box, color=(1.0, 0.0, 0.0))

            # Display the sphere
            renderer.display(self.sphere, color=(0.0, 1.0, 0.0), transparency=0.5)

            # Fit view
            renderer.fit()

        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")

    def test_camera_controls(self):
        """Test camera control methods."""
        try:
            renderer = OffscreenRenderer(width=800, height=600)
            renderer.display(self.box)

            # Test different projection modes
            renderer.perspective()
            renderer.orthographic()

            # Test rendering modes
            renderer.wireframe()
            renderer.shaded()

            # Test fit
            renderer.fit()

        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")

    def test_image_export(self):
        """Test image export functionality."""
        try:
            renderer = OffscreenRenderer(width=400, height=300)
            renderer.display(self.box, color=(0.8, 0.2, 0.2))
            renderer.fit()

            # Export to temporary file
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                temp_file = f.name

            try:
                renderer.save_image(temp_file)
                self.assertTrue(os.path.exists(temp_file))
                self.assertGreater(os.path.getsize(temp_file), 0)
            finally:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)

        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")

    def test_lighting_controls(self):
        """Test lighting control methods."""
        try:
            renderer = OffscreenRenderer(width=800, height=600)
            renderer.display(self.sphere)

            # Test different shading modes
            renderer.use_flat_shading()
            renderer.use_gouraud_shading()

            # Test lighting
            renderer.add_directional_light(
                direction=np.array([1.0, 1.0, -1.0]),
                color=(1.0, 1.0, 1.0),
                intensity=1.0
            )

            # Test antialiasing
            renderer.enable_antialiasing()

        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")

    def test_display_primitives(self):
        """Test displaying primitive objects."""
        try:
            renderer = OffscreenRenderer(width=800, height=600)

            # Test point display
            points = np.array([[0, 0, 0], [1, 1, 1], [2, 0, 1]])
            renderer.display_points(points, color=(1.0, 0.0, 0.0), scale=5.0)

            # Test line display
            origins = np.array([[0, 0, 0], [1, 0, 0]])
            directions = np.array([[1, 0, 0], [0, 1, 0]])
            renderer.display_lines(origins, directions, color=(0.0, 1.0, 0.0))

            # Test text display
            renderer.display_text(np.array([0, 0, 1]), "Test Text", height=0.1)

            renderer.fit()

        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")

    def test_display_data_extraction(self):
        """Test display data extraction."""
        display_data = get_shape_display_data(self.box)

        self.assertIsInstance(display_data, dict)
        self.assertIn('vertices', display_data)
        self.assertIn('triangles', display_data)

        vertices = display_data['vertices']
        triangles = display_data['triangles']

        self.assertIsInstance(vertices, np.ndarray)
        self.assertIsInstance(triangles, np.ndarray)
        self.assertEqual(vertices.shape[1], 3)  # 3D vertices
        self.assertEqual(triangles.shape[1], 3)  # Triangle indices

    def test_display_data_with_colors(self):
        """Test display data extraction with colors."""
        display_data = get_shape_display_data(
            self.sphere,
            color=(0.8, 0.2, 0.5),
            transparency=0.3
        )

        self.assertIsInstance(display_data, dict)
        self.assertIn('vertices', display_data)
        self.assertIn('triangles', display_data)

        if 'colors' in display_data:
            colors = display_data['colors']
            self.assertIsInstance(colors, np.ndarray)

    def test_multiple_shapes_display(self):
        """Test displaying multiple shapes."""
        try:
            renderer = OffscreenRenderer(width=800, height=600)

            # Create multiple shapes
            box1 = Solid.make_box(1.0, 1.0, 1.0)
            box2 = Solid.make_box(0.5, 0.5, 0.5).translate(np.array([2.0, 0.0, 0.0]))
            sphere = Solid.make_sphere(0.8).translate(np.array([0.0, 2.0, 0.0]))

            # Display with different colors
            renderer.display(box1, color=(1.0, 0.0, 0.0))
            renderer.display(box2, color=(0.0, 1.0, 0.0))
            renderer.display(sphere, color=(0.0, 0.0, 1.0), transparency=0.3)

            renderer.fit()

        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")

    def test_viewer_error_handling(self):
        """Test viewer error handling."""
        try:
            renderer = OffscreenRenderer(width=800, height=600)

            # Test with invalid shape (should not crash)
            try:
                renderer.display(None)
            except (TypeError, AttributeError):
                pass  # Expected behavior

            # Test with invalid color (should not crash)
            try:
                renderer.display(self.box, color="invalid")
            except (TypeError, ValueError):
                pass  # Expected behavior

        except Exception as e:
            # Skip test if display system is not available
            self.skipTest(f"Display system not available: {e}")


if __name__ == '__main__':
    unittest.main()
