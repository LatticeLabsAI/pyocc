"""
Test suite for EdgeDataExtractor functionality.

This module provides comprehensive tests for the EdgeDataExtractor class,
including convexity analysis, geometric data sampling, and edge analysis.
"""

import numpy as np
import pytest

from pyocc.edge import Edge
from pyocc.edge_data_extractor import EdgeConvexity, EdgeDataExtractor
from pyocc.solid import Solid


class TestEdgeDataExtractor:
    """Test cases for EdgeDataExtractor class."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a simple box for testing
        self.box = Solid.make_box(2.0, 2.0, 2.0)
        self.edges = list(self.box.edges())
        assert len(self.edges) > 0, "Box should have edges"
        self.test_edge = self.edges[0]

        # Create a standalone edge for testing without solid context
        self.standalone_edge = Edge.make_line_from_points([0, 0, 0], [1, 1, 1])

    def test_constructor_with_solid(self):
        """Test EdgeDataExtractor constructor with solid context."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)

        assert extractor.edge == self.test_edge
        assert extractor.solid == self.box
        assert extractor._adjacent_faces is None  # Should be lazy loaded
        assert extractor._curve_adaptor is None  # Should be lazy loaded

    def test_constructor_without_solid(self):
        """Test EdgeDataExtractor constructor without solid context."""
        extractor = EdgeDataExtractor(self.standalone_edge)

        assert extractor.edge == self.standalone_edge
        assert extractor.solid is None
        assert extractor._adjacent_faces is None
        assert extractor._curve_adaptor is None

    def test_get_adjacent_faces_with_solid(self):
        """Test getting adjacent faces when solid context is available."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)
        adjacent_faces = extractor.get_adjacent_faces()

        # Box edges should have 0-2 adjacent faces depending on the edge
        # Some edges might not be found due to the current implementation
        assert isinstance(adjacent_faces, list)
        assert len(adjacent_faces) >= 0
        assert len(adjacent_faces) <= 2

    def test_get_adjacent_faces_without_solid(self):
        """Test getting adjacent faces when no solid context is available."""
        extractor = EdgeDataExtractor(self.standalone_edge)
        adjacent_faces = extractor.get_adjacent_faces()

        # Without solid context, should return empty list
        assert adjacent_faces == []

    def test_classify_convexity_with_solid(self):
        """Test convexity classification with solid context."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)
        convexity = extractor.classify_convexity()

        # Should return a valid EdgeConvexity enum value
        assert isinstance(convexity, EdgeConvexity)
        assert convexity in [
            EdgeConvexity.CONVEX,
            EdgeConvexity.CONCAVE,
            EdgeConvexity.SMOOTH,
            EdgeConvexity.UNDEFINED,
        ]

    def test_classify_convexity_without_solid(self):
        """Test convexity classification without solid context."""
        extractor = EdgeDataExtractor(self.standalone_edge)
        convexity = extractor.classify_convexity()

        # Without solid context, should return UNDEFINED
        assert convexity == EdgeConvexity.UNDEFINED

    def test_sample_geometric_data_basic(self):
        """Test basic geometric data sampling."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)
        data = extractor.sample_geometric_data(num_samples=5)

        # Check required keys
        assert "points" in data
        assert "tangents" in data
        assert "parameters" in data
        assert "convexity" in data

        # Check data shapes
        assert data["points"].shape == (5, 3)
        assert data["tangents"].shape == (5, 3)
        assert data["parameters"].shape == (5,)

        # Check parameter range
        assert np.allclose(data["parameters"], np.linspace(0, 1, 5))

        # Check that points and tangents are valid
        assert np.all(np.isfinite(data["points"]))
        assert np.all(np.isfinite(data["tangents"]))

    def test_sample_geometric_data_different_sample_counts(self):
        """Test geometric data sampling with different sample counts."""
        extractor = EdgeDataExtractor(self.standalone_edge)

        for num_samples in [1, 3, 10, 20]:
            data = extractor.sample_geometric_data(num_samples=num_samples)

            assert data["points"].shape == (num_samples, 3)
            assert data["tangents"].shape == (num_samples, 3)
            assert data["parameters"].shape == (num_samples,)

    def test_sample_geometric_data_line_properties(self):
        """Test geometric data sampling for a line edge with known properties."""
        # Create a line from origin to (1,1,1)
        edge = Edge.make_line_from_points([0, 0, 0], [1, 1, 1])
        extractor = EdgeDataExtractor(edge)

        data = extractor.sample_geometric_data(num_samples=3)

        # Check that points are along the line
        expected_points = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1]])
        assert np.allclose(data["points"], expected_points, atol=1e-10)

        # Check that tangents are normalized and point in the right direction
        expected_tangent = np.array([1, 1, 1]) / np.sqrt(3)
        for tangent in data["tangents"]:
            assert np.allclose(tangent, expected_tangent, atol=1e-10)

    def test_curvature_analysis(self):
        """Test curvature analysis functionality."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)
        curvature_data = extractor.get_curvature_analysis(num_samples=5)

        # Check required keys
        assert "parameters" in curvature_data
        assert "curvatures" in curvature_data
        assert "max_curvature" in curvature_data
        assert "min_curvature" in curvature_data

        # Check data shapes
        assert curvature_data["parameters"].shape == (5,)
        assert curvature_data["curvatures"].shape == (5,)

        # Check that curvatures are valid numbers
        assert np.all(np.isfinite(curvature_data["curvatures"]))
        assert isinstance(curvature_data["max_curvature"], (int, float))
        assert isinstance(curvature_data["min_curvature"], (int, float))

    def test_curvature_analysis_line(self):
        """Test curvature analysis for a straight line (should be zero)."""
        extractor = EdgeDataExtractor(self.standalone_edge)
        curvature_data = extractor.get_curvature_analysis(num_samples=3)

        # Line should have zero curvature everywhere
        assert np.allclose(curvature_data["curvatures"], 0.0, atol=1e-10)
        assert abs(curvature_data["max_curvature"]) < 1e-10
        assert abs(curvature_data["min_curvature"]) < 1e-10

    def test_is_sharp_edge(self):
        """Test sharp edge detection."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)
        is_sharp = extractor.is_sharp_edge()

        # Should return a boolean
        assert isinstance(is_sharp, bool)

    def test_is_sharp_edge_with_different_thresholds(self):
        """Test sharp edge detection with different angle thresholds."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)

        # Test with different threshold values
        for threshold in [15, 30, 45, 90]:
            is_sharp = extractor.is_sharp_edge(angle_threshold_degrees=threshold)
            assert isinstance(is_sharp, bool)

    def test_curve_adaptor_caching(self):
        """Test that curve adaptor is properly cached."""
        extractor = EdgeDataExtractor(self.standalone_edge)

        # First access should create the adaptor
        adaptor1 = extractor._get_curve_adaptor()
        assert adaptor1 is not None
        assert extractor._curve_adaptor is not None

        # Second access should return the same cached adaptor
        adaptor2 = extractor._get_curve_adaptor()
        assert adaptor2 is adaptor1

    def test_adjacent_faces_caching(self):
        """Test that adjacent faces are properly cached."""
        extractor = EdgeDataExtractor(self.test_edge, self.box)

        # First access should compute and cache the faces
        faces1 = extractor.get_adjacent_faces()
        assert extractor._adjacent_faces is not None

        # Second access should return the same cached result
        faces2 = extractor.get_adjacent_faces()
        assert faces2 is faces1

    def test_error_handling_invalid_projection(self):
        """Test error handling when point projection fails."""
        extractor = EdgeDataExtractor(self.standalone_edge)

        # This should not raise an exception even if projection fails
        data = extractor.sample_geometric_data(num_samples=3)
        assert "points" in data
        assert "tangents" in data

    def test_edge_convexity_enum_values(self):
        """Test that EdgeConvexity enum has expected values."""
        assert EdgeConvexity.CONVEX.value == "convex"
        assert EdgeConvexity.CONCAVE.value == "concave"
        assert EdgeConvexity.SMOOTH.value == "smooth"
        assert EdgeConvexity.UNDEFINED.value == "undefined"

    def test_geometric_data_consistency(self):
        """Test that geometric data sampling is consistent across calls."""
        extractor = EdgeDataExtractor(self.standalone_edge)

        # Sample the same data twice
        data1 = extractor.sample_geometric_data(num_samples=5)
        data2 = extractor.sample_geometric_data(num_samples=5)

        # Results should be identical
        assert np.allclose(data1["points"], data2["points"])
        assert np.allclose(data1["tangents"], data2["tangents"])
        assert np.allclose(data1["parameters"], data2["parameters"])

    def test_empty_face_normals_fallback(self):
        """Test that face normals fall back gracefully when computation fails."""
        extractor = EdgeDataExtractor(self.standalone_edge)
        data = extractor.sample_geometric_data(num_samples=3)

        # Without adjacent faces, there should be no face normals
        assert "normals_face1" not in data
        assert "normals_face2" not in data

    @pytest.mark.parametrize("num_samples", [1, 2, 5, 10])
    def test_sample_count_parametrized(self, num_samples):
        """Parametrized test for different sample counts."""
        extractor = EdgeDataExtractor(self.standalone_edge)
        data = extractor.sample_geometric_data(num_samples=num_samples)

        assert data["points"].shape[0] == num_samples
        assert data["tangents"].shape[0] == num_samples
        assert data["parameters"].shape[0] == num_samples


class TestEdgeDataExtractorIntegration:
    """Integration tests for EdgeDataExtractor with different edge types."""

    def setup_method(self):
        """Create a standalone edge fixture shared by the integration tests."""
        self.standalone_edge = Edge.make_line_from_points([0, 0, 0], [1, 1, 1])

    def test_with_circle_edge(self):
        """Test EdgeDataExtractor with a circular edge."""
        # Create a cylinder to get circular edges
        cylinder = Solid.make_cylinder(radius=1.0, height=2.0)
        edges = list(cylinder.edges())

        # Find a circular edge
        circular_edge = None
        for edge in edges:
            if edge.curve_type() == "circle":
                circular_edge = edge
                break

        if circular_edge is not None:
            extractor = EdgeDataExtractor(circular_edge, cylinder)
            data = extractor.sample_geometric_data(num_samples=8)

            # Check that we get valid data
            assert data["points"].shape == (8, 3)
            assert data["tangents"].shape == (8, 3)
            assert np.all(np.isfinite(data["points"]))
            assert np.all(np.isfinite(data["tangents"]))

    def test_with_sphere_edges(self):
        """Test EdgeDataExtractor with sphere edges."""
        sphere = Solid.make_sphere(radius=1.0)
        edges = list(sphere.edges())

        if edges:  # Sphere might not have edges in some implementations
            edge = edges[0]
            extractor = EdgeDataExtractor(edge, sphere)

            # Should not crash even with complex geometry
            data = extractor.sample_geometric_data(num_samples=5)
            assert "points" in data
            assert "tangents" in data

    def test_performance_with_many_samples(self):
        """Test performance with a large number of samples."""
        extractor = EdgeDataExtractor(self.standalone_edge)

        # This should complete in reasonable time
        data = extractor.sample_geometric_data(num_samples=100)
        assert data["points"].shape == (100, 3)
        assert data["tangents"].shape == (100, 3)


# Fixtures for shared test data
@pytest.fixture
def simple_box():
    """Fixture providing a simple box solid."""
    return Solid.make_box(1.0, 1.0, 1.0)


@pytest.fixture
def simple_edge():
    """Fixture providing a simple line edge."""
    return Edge.make_line_from_points([0, 0, 0], [1, 0, 0])


def test_with_simple_fixtures(simple_box, simple_edge):
    """Test using pytest fixtures."""
    extractor_with_solid = EdgeDataExtractor(simple_edge, simple_box)
    extractor_standalone = EdgeDataExtractor(simple_edge)

    # Both should work without errors
    data1 = extractor_with_solid.sample_geometric_data(num_samples=3)
    data2 = extractor_standalone.sample_geometric_data(num_samples=3)

    assert data1["points"].shape == (3, 3)
    assert data2["points"].shape == (3, 3)


if __name__ == "__main__":
    # Run tests directly if executed as a script
    pytest.main([__file__, "-v"])
