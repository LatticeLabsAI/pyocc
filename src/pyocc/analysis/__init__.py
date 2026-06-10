"""
Analysis modules for pyocc.

This package provides analysis tools for geometric shapes including
section analysis and other geometric analysis utilities.
"""

from .section import (
    SectionResult,
    SectionType,
    create_planar_section,
    create_multiple_sections,
    analyze_section_properties,
    find_section_at_point,
    section_along_curve
)

__all__ = [
    'SectionResult',
    'SectionType', 
    'create_planar_section',
    'create_multiple_sections',
    'analyze_section_properties',
    'find_section_at_point',
    'section_along_curve'
]
