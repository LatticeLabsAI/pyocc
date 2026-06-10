"""
Shape hashing and comparison utilities for pyocc.

This module provides advanced comparison, hashing, and similarity analysis
for CAD shapes beyond basic pointer equality.
"""
import hashlib
import numpy as np
from typing import Dict, Any, Optional, Tuple, TYPE_CHECKING
from enum import Enum

from OCC.Core.BRepTools import BRepTools_ShapeSet
from OCC.Core.BRepGProp import brepgprop_VolumeProperties, brepgprop_SurfaceProperties
from OCC.Core.GProp import GProp_GProps
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib_Add
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopAbs import TopAbs_VERTEX, TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCC.Core.BRep import BRep_Tool
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.Precision import precision_Confusion

if TYPE_CHECKING:
    from .shape import Shape


class ComparisonLevel(Enum):
    """Levels of shape comparison detail."""
    POINTER = "pointer"           # Exact pointer comparison (fastest)
    TOPOLOGY = "topology"         # Topological structure comparison
    GEOMETRY = "geometry"         # Geometric properties comparison
    DETAILED = "detailed"         # Detailed geometric analysis (slowest)


class ShapeFingerprint:
    """
    A geometric fingerprint for shape comparison and hashing.

    Contains various geometric and topological properties that can be
    used for fast shape comparison and similarity analysis.
    """

    def __init__(self, shape: 'Shape'):
        """
        Create a fingerprint for the given shape.

        Args:
            shape: Shape to fingerprint
        """
        self.shape = shape
        self._compute_fingerprint()

    def _compute_fingerprint(self):
        """Compute the geometric fingerprint."""
        topods_shape = self.shape.topods_shape()

        # Topological counts
        self.num_vertices = self._count_entities(topods_shape, TopAbs_VERTEX)
        self.num_edges = self._count_entities(topods_shape, TopAbs_EDGE)
        self.num_faces = self._count_entities(topods_shape, TopAbs_FACE)
        self.num_solids = self._count_entities(topods_shape, TopAbs_SOLID)

        # Geometric properties
        self.volume = self._compute_volume(topods_shape)
        self.surface_area = self._compute_surface_area(topods_shape)
        self.bounding_box = self._compute_bounding_box(topods_shape)
        self.center_of_mass = self._compute_center_of_mass(topods_shape)

        # Derived properties
        self.diagonal_length = self._compute_diagonal_length()
        self.compactness = self._compute_compactness()

        # Shape signature (hash of geometric data)
        self.signature = self._compute_signature()

    def _count_entities(self, shape, entity_type) -> int:
        """Count entities of a specific type."""
        count = 0
        explorer = TopExp_Explorer(shape, entity_type)
        while explorer.More():
            count += 1
            explorer.Next()
        return count

    def _compute_volume(self, shape) -> float:
        """Compute shape volume."""
        try:
            props = GProp_GProps()
            brepgprop_VolumeProperties(shape, props)
            return props.Mass()
        except:
            return 0.0

    def _compute_surface_area(self, shape) -> float:
        """Compute shape surface area."""
        try:
            props = GProp_GProps()
            brepgprop_SurfaceProperties(shape, props)
            return props.Mass()
        except:
            return 0.0

    def _compute_bounding_box(self, shape) -> Tuple[np.ndarray, np.ndarray]:
        """Compute bounding box."""
        try:
            bbox = Bnd_Box()
            brepbndlib_Add(shape, bbox)
            if not bbox.IsVoid():
                xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
                return (
                    np.array([xmin, ymin, zmin]),
                    np.array([xmax, ymax, zmax])
                )
        except:
            pass

        return (np.zeros(3), np.zeros(3))

    def _compute_center_of_mass(self, shape) -> np.ndarray:
        """Compute center of mass."""
        try:
            props = GProp_GProps()
            brepgprop_VolumeProperties(shape, props)
            if props.Mass() > precision_Confusion():
                center = props.CentreOfMass()
                return np.array([center.X(), center.Y(), center.Z()])
            else:
                # Try surface properties if volume is zero
                brepgprop_SurfaceProperties(shape, props)
                if props.Mass() > precision_Confusion():
                    center = props.CentreOfMass()
                    return np.array([center.X(), center.Y(), center.Z()])
        except:
            pass

        return np.zeros(3)

    def _compute_diagonal_length(self) -> float:
        """Compute bounding box diagonal length."""
        min_pt, max_pt = self.bounding_box
        return np.linalg.norm(max_pt - min_pt)

    def _compute_compactness(self) -> float:
        """Compute shape compactness (volume to surface area ratio)."""
        if self.surface_area > precision_Confusion():
            return self.volume / self.surface_area
        return 0.0

    def _compute_signature(self) -> str:
        """Compute a hash signature of the geometric properties."""
        # Create a deterministic representation of the shape properties
        data_string = (
            f"{self.num_vertices}:{self.num_edges}:{self.num_faces}:{self.num_solids}:"
            f"{self.volume:.6f}:{self.surface_area:.6f}:"
            f"{self.diagonal_length:.6f}:{self.compactness:.6f}:"
            f"{self.center_of_mass[0]:.6f}:{self.center_of_mass[1]:.6f}:{self.center_of_mass[2]:.6f}"
        )

        return hashlib.md5(data_string.encode()).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Convert fingerprint to dictionary."""
        return {
            'num_vertices': self.num_vertices,
            'num_edges': self.num_edges,
            'num_faces': self.num_faces,
            'num_solids': self.num_solids,
            'volume': self.volume,
            'surface_area': self.surface_area,
            'bounding_box_min': self.bounding_box[0].tolist(),
            'bounding_box_max': self.bounding_box[1].tolist(),
            'center_of_mass': self.center_of_mass.tolist(),
            'diagonal_length': self.diagonal_length,
            'compactness': self.compactness,
            'signature': self.signature
        }


def compute_shape_hash(shape: 'Shape', level: ComparisonLevel = ComparisonLevel.GEOMETRY) -> str:
    """
    Compute a hash string for a shape based on its geometric properties.

    Args:
        shape: Shape to hash
        level: Level of detail for the hash computation

    Returns:
        Hash string representing the shape
    """
    if level == ComparisonLevel.POINTER:
        # Use built-in OCC hash
        return str(shape.topods_shape().HashCode(999999))

    elif level == ComparisonLevel.TOPOLOGY:
        # Hash based on topological structure
        fingerprint = ShapeFingerprint(shape)
        topo_data = f"{fingerprint.num_vertices}:{fingerprint.num_edges}:{fingerprint.num_faces}:{fingerprint.num_solids}"
        return hashlib.md5(topo_data.encode()).hexdigest()

    elif level == ComparisonLevel.GEOMETRY:
        # Hash based on geometric properties
        fingerprint = ShapeFingerprint(shape)
        return fingerprint.signature

    elif level == ComparisonLevel.DETAILED:
        # Detailed hash including shape data
        return _compute_detailed_hash(shape)

    else:
        raise ValueError(f"Unknown comparison level: {level}")


def shapes_equal(shape1: 'Shape', shape2: 'Shape',
                level: ComparisonLevel = ComparisonLevel.GEOMETRY,
                tolerance: float = 1e-6) -> bool:
    """
    Compare two shapes for equality at the specified level of detail.

    Args:
        shape1: First shape to compare
        shape2: Second shape to compare
        level: Level of detail for comparison
        tolerance: Geometric tolerance for floating-point comparisons

    Returns:
        True if shapes are considered equal at the specified level
    """
    if level == ComparisonLevel.POINTER:
        # Exact pointer comparison
        return shape1.topods_shape().IsSame(shape2.topods_shape())

    elif level == ComparisonLevel.TOPOLOGY:
        # Compare topological structure
        fp1 = ShapeFingerprint(shape1)
        fp2 = ShapeFingerprint(shape2)
        return (fp1.num_vertices == fp2.num_vertices and
                fp1.num_edges == fp2.num_edges and
                fp1.num_faces == fp2.num_faces and
                fp1.num_solids == fp2.num_solids)

    elif level == ComparisonLevel.GEOMETRY:
        # Compare geometric properties
        fp1 = ShapeFingerprint(shape1)
        fp2 = ShapeFingerprint(shape2)
        return _geometric_properties_equal(fp1, fp2, tolerance)

    elif level == ComparisonLevel.DETAILED:
        # Detailed comparison
        return _detailed_shapes_equal(shape1, shape2, tolerance)

    else:
        raise ValueError(f"Unknown comparison level: {level}")


def shape_similarity(shape1: 'Shape', shape2: 'Shape') -> float:
    """
    Compute similarity score between two shapes (0.0 to 1.0).

    Args:
        shape1: First shape
        shape2: Second shape

    Returns:
        Similarity score where 1.0 means identical and 0.0 means completely different
    """
    fp1 = ShapeFingerprint(shape1)
    fp2 = ShapeFingerprint(shape2)

    # Compare various properties and weight them
    scores = []

    # Topological similarity
    topo_score = _topology_similarity(fp1, fp2)
    scores.append(topo_score * 0.3)  # 30% weight

    # Volume similarity
    vol_score = _property_similarity(fp1.volume, fp2.volume)
    scores.append(vol_score * 0.25)  # 25% weight

    # Surface area similarity
    area_score = _property_similarity(fp1.surface_area, fp2.surface_area)
    scores.append(area_score * 0.25)  # 25% weight

    # Bounding box similarity
    bbox_score = _bounding_box_similarity(fp1.bounding_box, fp2.bounding_box)
    scores.append(bbox_score * 0.2)  # 20% weight

    return sum(scores)


def _geometric_properties_equal(fp1: ShapeFingerprint, fp2: ShapeFingerprint,
                               tolerance: float) -> bool:
    """Compare geometric properties of two fingerprints."""
    return (abs(fp1.volume - fp2.volume) < tolerance and
            abs(fp1.surface_area - fp2.surface_area) < tolerance and
            abs(fp1.diagonal_length - fp2.diagonal_length) < tolerance and
            np.allclose(fp1.center_of_mass, fp2.center_of_mass, atol=tolerance))


def _detailed_shapes_equal(shape1: 'Shape', shape2: 'Shape', tolerance: float) -> bool:
    """Perform detailed shape comparison."""
    # This is a placeholder for more sophisticated comparison
    # Could include vertex-by-vertex comparison, curve analysis, etc.
    return shapes_equal(shape1, shape2, ComparisonLevel.GEOMETRY, tolerance)


def _compute_detailed_hash(shape: 'Shape') -> str:
    """Compute a detailed hash including shape geometry."""
    # This is a simplified implementation
    # A full implementation would analyze curve parameters, surface equations, etc.

    fingerprint = ShapeFingerprint(shape)

    # Add some geometric detail
    topods_shape = shape.topods_shape()
    detail_data = []

    # Sample face curvatures
    explorer = TopExp_Explorer(topods_shape, TopAbs_FACE)
    face_count = 0
    while explorer.More() and face_count < 10:  # Limit to first 10 faces
        face = explorer.Current()
        try:
            surface = BRepAdaptor_Surface(face)
            # Sample curvature at center
            u_mid = (surface.FirstUParameter() + surface.LastUParameter()) / 2
            v_mid = (surface.FirstVParameter() + surface.LastVParameter()) / 2

            props = GeomLProp_SLProps(surface.Surface(), u_mid, v_mid, 2, precision_Confusion())
            if props.IsCurvatureDefined():
                k1 = props.MaxCurvature()
                k2 = props.MinCurvature()
                detail_data.append(f"{k1:.6f}:{k2:.6f}")
        except:
            pass

        explorer.Next()
        face_count += 1

    combined_data = fingerprint.signature + ":" + ":".join(detail_data)
    return hashlib.sha256(combined_data.encode()).hexdigest()


def _topology_similarity(fp1: ShapeFingerprint, fp2: ShapeFingerprint) -> float:
    """Compute topological similarity between fingerprints."""
    # Compare entity counts
    if (fp1.num_vertices == 0 and fp2.num_vertices == 0 and
        fp1.num_edges == 0 and fp2.num_edges == 0 and
        fp1.num_faces == 0 and fp2.num_faces == 0):
        return 1.0

    total_entities_1 = fp1.num_vertices + fp1.num_edges + fp1.num_faces + fp1.num_solids
    total_entities_2 = fp2.num_vertices + fp2.num_edges + fp2.num_faces + fp2.num_solids

    if total_entities_1 == 0 and total_entities_2 == 0:
        return 1.0
    if total_entities_1 == 0 or total_entities_2 == 0:
        return 0.0

    # Compute similarity for each entity type
    v_sim = _count_similarity(fp1.num_vertices, fp2.num_vertices)
    e_sim = _count_similarity(fp1.num_edges, fp2.num_edges)
    f_sim = _count_similarity(fp1.num_faces, fp2.num_faces)
    s_sim = _count_similarity(fp1.num_solids, fp2.num_solids)

    return (v_sim + e_sim + f_sim + s_sim) / 4.0


def _property_similarity(val1: float, val2: float) -> float:
    """Compute similarity between two property values."""
    if val1 == 0 and val2 == 0:
        return 1.0
    if val1 == 0 or val2 == 0:
        return 0.0

    ratio = min(val1, val2) / max(val1, val2)
    return ratio


def _count_similarity(count1: int, count2: int) -> float:
    """Compute similarity between two counts."""
    if count1 == count2:
        return 1.0
    if count1 == 0 or count2 == 0:
        return 0.0

    return min(count1, count2) / max(count1, count2)


def _bounding_box_similarity(bbox1: Tuple[np.ndarray, np.ndarray],
                            bbox2: Tuple[np.ndarray, np.ndarray]) -> float:
    """Compute bounding box similarity."""
    min1, max1 = bbox1
    min2, max2 = bbox2

    size1 = max1 - min1
    size2 = max2 - min2

    # Compare sizes in each dimension
    similarities = []
    for i in range(3):
        if size1[i] == 0 and size2[i] == 0:
            similarities.append(1.0)
        elif size1[i] == 0 or size2[i] == 0:
            similarities.append(0.0)
        else:
            similarities.append(min(size1[i], size2[i]) / max(size1[i], size2[i]))

    return sum(similarities) / 3.0


# Export all public functions and classes
__all__ = [
    'ComparisonLevel',
    'ShapeFingerprint',
    'compute_shape_hash',
    'shapes_equal',
    'shape_similarity'
]
