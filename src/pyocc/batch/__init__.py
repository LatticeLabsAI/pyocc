"""
Batch processing modules for pyocc.

This package provides batch processing tools for rendering multiple views
and other batch operations on geometric shapes.
"""

from .render_multiview import (
    BatchProcessor,
    MultiViewRenderer,
    RenderSettings,
    ViewAngle,
    create_comparison_grid,
    create_documentation_images,
    render_animation_frames,
)

__all__ = [
    "MultiViewRenderer",
    "RenderSettings",
    "ViewAngle",
    "BatchProcessor",
    "create_documentation_images",
    "create_comparison_grid",
    "render_animation_frames",
]
