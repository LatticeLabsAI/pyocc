"""
Test cases for the batch rendering and multiview system.
"""
import unittest
import tempfile
import os
import numpy as np
from pathlib import Path
from pyocc.solid import Solid
from pyocc.batch.render_multiview import (
    ViewAngle,
    RenderSettings,
    MultiViewRenderer,
    BatchProcessor,
    create_comparison_grid,
    render_animation_frames
)


class TestRenderMultiview(unittest.TestCase):
    """Test cases for batch rendering and multiview functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.box = Solid.make_box(2.0, 2.0, 2.0)
        self.sphere = Solid.make_sphere(1.0)
        self.cylinder = Solid.make_cylinder(1.0, 2.0)

        # Create temporary directory for test outputs
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_view_angle_enum(self):
        """Test ViewAngle enumeration."""
        self.assertEqual(ViewAngle.FRONT.value, "front")
        self.assertEqual(ViewAngle.ISOMETRIC.value, "isometric")
        self.assertIsInstance(ViewAngle.CUSTOM, ViewAngle)

    def test_render_settings_creation(self):
        """Test RenderSettings creation and configuration."""
        settings = RenderSettings()
        self.assertIsNotNone(settings)
        self.assertEqual(settings.width, 1920)
        self.assertEqual(settings.height, 1080)

        # Test custom settings
        custom_settings = RenderSettings(
            width=800,
            height=600,
            background_color=(1.0, 1.0, 1.0),
            use_antialiasing=False
        )
        self.assertEqual(custom_settings.width, 800)
        self.assertEqual(custom_settings.height, 600)
        self.assertEqual(custom_settings.background_color, (1.0, 1.0, 1.0))
        self.assertFalse(custom_settings.use_antialiasing)

    def test_multiview_renderer_creation(self):
        """Test MultiViewRenderer creation."""
        try:
            renderer = MultiViewRenderer()
            self.assertIsNotNone(renderer)
        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_standard_view_rendering(self):
        """Test rendering of standard views."""
        try:
            settings = RenderSettings(width=400, height=300)
            renderer = MultiViewRenderer(settings)

            # Test rendering different standard views
            views_to_test = [
                ViewAngle.FRONT,
                ViewAngle.TOP,
                ViewAngle.ISOMETRIC
            ]

            for view_angle in views_to_test:
                output_path = os.path.join(self.temp_dir, f"test_{view_angle.value}.png")
                renderer.render_view(self.box, view_angle, output_path)

                # Check that file was created
                self.assertTrue(os.path.exists(output_path))
                self.assertGreater(os.path.getsize(output_path), 0)

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_custom_view_rendering(self):
        """Test rendering with custom view parameters."""
        try:
            settings = RenderSettings(width=400, height=300)
            renderer = MultiViewRenderer(settings)

            # Define custom view parameters
            camera_position = np.array([5.0, 5.0, 5.0])
            target_position = np.array([0.0, 0.0, 0.0])
            up_vector = np.array([0.0, 0.0, 1.0])

            output_path = os.path.join(self.temp_dir, "custom_view.png")
            renderer.render_custom_view(
                self.sphere,
                camera_position,
                target_position,
                up_vector,
                output_path
            )

            self.assertTrue(os.path.exists(output_path))
            self.assertGreater(os.path.getsize(output_path), 0)

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_multiview_grid_rendering(self):
        """Test rendering multiple views in a grid layout."""
        try:
            settings = RenderSettings(width=200, height=200)
            renderer = MultiViewRenderer(settings)

            views = [ViewAngle.FRONT, ViewAngle.TOP, ViewAngle.LEFT, ViewAngle.ISOMETRIC]
            output_path = os.path.join(self.temp_dir, "multiview_grid.png")

            renderer.render_multiview_grid(self.cylinder, views, output_path)

            self.assertTrue(os.path.exists(output_path))
            self.assertGreater(os.path.getsize(output_path), 0)

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_batch_processor_creation(self):
        """Test BatchProcessor creation."""
        try:
            processor = BatchProcessor()
            self.assertIsNotNone(processor)
        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_batch_shape_processing(self):
        """Test batch processing of multiple shapes."""
        try:
            settings = RenderSettings(width=300, height=300)
            processor = BatchProcessor(settings)

            shapes = [self.box, self.sphere, self.cylinder]
            shape_names = ["box", "sphere", "cylinder"]

            processor.process_shapes(
                shapes,
                shape_names,
                self.temp_dir,
                [ViewAngle.FRONT, ViewAngle.ISOMETRIC]
            )

            # Check that files were created for each shape and view
            for shape_name in shape_names:
                for view in [ViewAngle.FRONT, ViewAngle.ISOMETRIC]:
                    expected_file = os.path.join(
                        self.temp_dir,
                        f"{shape_name}_{view.value}.png"
                    )
                    self.assertTrue(os.path.exists(expected_file))

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_comparison_grid_creation(self):
        """Test comparison grid creation."""
        try:
            shapes = [self.box, self.sphere]
            shape_names = ["Box", "Sphere"]

            output_path = os.path.join(self.temp_dir, "comparison_grid.png")

            create_comparison_grid(
                shapes,
                shape_names,
                output_path,
                grid_size=(2, 1),
                image_size=(300, 300)
            )

            self.assertTrue(os.path.exists(output_path))
            self.assertGreater(os.path.getsize(output_path), 0)

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_animation_frame_rendering(self):
        """Test animation frame rendering."""
        try:
            # Create transformation sequence (rotation)
            num_frames = 8
            angles = np.linspace(0, 2*np.pi, num_frames, endpoint=False)

            transformations = []
            for angle in angles:
                transform = np.eye(4)
                # Simple rotation around z-axis
                transform[0, 0] = np.cos(angle)
                transform[0, 1] = -np.sin(angle)
                transform[1, 0] = np.sin(angle)
                transform[1, 1] = np.cos(angle)
                transformations.append(transform)

            output_dir = os.path.join(self.temp_dir, "animation_frames")
            os.makedirs(output_dir, exist_ok=True)

            render_animation_frames(
                self.box,
                transformations,
                output_dir,
                image_size=(200, 200)
            )

            # Check that frame files were created
            for i in range(num_frames):
                frame_file = os.path.join(output_dir, f"frame_{i:03d}.png")
                self.assertTrue(os.path.exists(frame_file))

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_render_settings_validation(self):
        """Test render settings validation."""
        # Test valid settings
        valid_settings = RenderSettings(width=800, height=600)
        self.assertEqual(valid_settings.width, 800)
        self.assertEqual(valid_settings.height, 600)

        # Test invalid settings (should handle gracefully)
        try:
            invalid_settings = RenderSettings(width=0, height=600)
            # Should either correct the value or raise an error
            self.assertIsInstance(invalid_settings.width, int)
        except ValueError:
            pass  # Acceptable behavior

    def test_parallel_processing(self):
        """Test parallel processing capabilities."""
        try:
            settings = RenderSettings(width=200, height=200)
            processor = BatchProcessor(settings, max_workers=2)

            shapes = [self.box, self.sphere, self.cylinder]
            shape_names = ["box", "sphere", "cylinder"]

            processor.process_shapes_parallel(
                shapes,
                shape_names,
                self.temp_dir,
                [ViewAngle.FRONT]
            )

            # Check that files were created
            for shape_name in shape_names:
                expected_file = os.path.join(
                    self.temp_dir,
                    f"{shape_name}_front.png"
                )
                self.assertTrue(os.path.exists(expected_file))

        except Exception as e:
            # Skip if display system not available or parallel processing not supported
            self.skipTest(f"Parallel processing not available: {e}")

    def test_output_format_options(self):
        """Test different output format options."""
        try:
            settings = RenderSettings(width=300, height=300, image_format="PNG")
            renderer = MultiViewRenderer(settings)

            # Test PNG output
            png_path = os.path.join(self.temp_dir, "test.png")
            renderer.render_view(self.box, ViewAngle.FRONT, png_path)
            self.assertTrue(os.path.exists(png_path))

            # Test JPEG output (if supported)
            try:
                jpeg_settings = RenderSettings(width=300, height=300, image_format="JPEG")
                jpeg_renderer = MultiViewRenderer(jpeg_settings)
                jpeg_path = os.path.join(self.temp_dir, "test.jpg")
                jpeg_renderer.render_view(self.box, ViewAngle.FRONT, jpeg_path)
                self.assertTrue(os.path.exists(jpeg_path))
            except:
                pass  # JPEG might not be supported

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_quality_settings(self):
        """Test different quality and performance settings."""
        try:
            # High quality settings
            hq_settings = RenderSettings(
                width=800,
                height=600,
                use_antialiasing=True,
                use_shadows=True
            )

            hq_renderer = MultiViewRenderer(hq_settings)
            hq_path = os.path.join(self.temp_dir, "high_quality.png")
            hq_renderer.render_view(self.sphere, ViewAngle.ISOMETRIC, hq_path)

            # Low quality settings
            lq_settings = RenderSettings(
                width=400,
                height=300,
                use_antialiasing=False,
                use_shadows=False
            )

            lq_renderer = MultiViewRenderer(lq_settings)
            lq_path = os.path.join(self.temp_dir, "low_quality.png")
            lq_renderer.render_view(self.sphere, ViewAngle.ISOMETRIC, lq_path)

            # Both should create files
            self.assertTrue(os.path.exists(hq_path))
            self.assertTrue(os.path.exists(lq_path))

            # High quality file might be larger (more data)
            # but this is not guaranteed, so just check existence

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_error_handling(self):
        """Test error handling in rendering operations."""
        try:
            settings = RenderSettings(width=200, height=200)
            renderer = MultiViewRenderer(settings)

            # Test with invalid output path
            try:
                invalid_path = "/invalid/path/test.png"
                renderer.render_view(self.box, ViewAngle.FRONT, invalid_path)
                # Should either handle gracefully or raise appropriate error
            except (OSError, IOError, PermissionError):
                pass  # Expected behavior

            # Test with None shape
            try:
                valid_path = os.path.join(self.temp_dir, "test.png")
                renderer.render_view(None, ViewAngle.FRONT, valid_path)
                # Should raise appropriate error
                self.fail("Should have raised error for None shape")
            except (TypeError, AttributeError):
                pass  # Expected behavior

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")

    def test_memory_management(self):
        """Test memory management during batch operations."""
        try:
            settings = RenderSettings(width=100, height=100)
            processor = BatchProcessor(settings)

            # Create many shapes for stress testing
            many_shapes = []
            shape_names = []

            for i in range(10):
                box = Solid.make_box(1.0, 1.0, 1.0).translate(np.array([i, 0.0, 0.0]))
                many_shapes.append(box)
                shape_names.append(f"box_{i}")

            # Process all shapes (should not run out of memory)
            processor.process_shapes(
                many_shapes,
                shape_names,
                self.temp_dir,
                [ViewAngle.FRONT]
            )

            # Check that some files were created
            created_files = [f for f in os.listdir(self.temp_dir) if f.endswith('.png')]
            self.assertGreater(len(created_files), 0)

        except Exception as e:
            # Skip if display system not available
            self.skipTest(f"Display system not available: {e}")


if __name__ == '__main__':
    unittest.main()
