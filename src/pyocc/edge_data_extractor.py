"""
Edge data extraction for pyocc.

This module provides the EdgeDataExtractor class which analyzes the geometric
relationship between faces that meet at an edge, including convexity analysis
and geometric data sampling along edges.
"""
import numpy as np
from enum import Enum
from typing import List, Tuple, Dict, Optional
import logging

from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.GeomLProp import GeomLProp_CLProps, GeomLProp_SLProps
from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Dir
from OCC.Core.Precision import precision_Confusion
from OCC.Core.BRepLib import BRepLib_FindSurface
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf


class EdgeConvexity(Enum):
    """Enum for edge convexity classification."""
    CONVEX = "convex"      # Faces form an outward-pointing edge (like box corner)
    CONCAVE = "concave"    # Faces form an inward-pointing edge (like groove)
    SMOOTH = "smooth"      # Faces are tangent at the edge (like filleted corner)
    UNDEFINED = "undefined" # Cannot determine or edge has only one face


class EdgeDataExtractor:
    """
    Extract geometric data along edges for convexity analysis.

    This class analyzes the geometric relationship between faces that meet at an edge,
    providing convexity classification and sampling geometric properties along the edge.
    """

    def __init__(self, edge, solid=None):
        """
        Initialize the EdgeDataExtractor.

        Args:
            edge: pyocc.Edge object to analyze
            solid: Optional pyocc.Solid object to get face adjacency information
        """
        self.edge = edge
        self.solid = solid
        self._adjacent_faces = None
        self._curve_adaptor = None

    def _get_curve_adaptor(self):
        """Get the curve adaptor for the edge."""
        if self._curve_adaptor is None:
            self._curve_adaptor = BRepAdaptor_Curve(self.edge.topods_edge())
        return self._curve_adaptor

    def get_adjacent_faces(self):
        """
        Get the faces adjacent to this edge.

        Returns:
            List of pyocc.Face objects adjacent to the edge
        """
        if self._adjacent_faces is not None:
            return self._adjacent_faces

        if self.solid is None:
            # Without a solid context, we can't determine adjacent faces
            self._adjacent_faces = []
            return self._adjacent_faces

        # Use TopExp to find faces adjacent to the edge
        edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
        topexp.MapShapesAndAncestors(
            self.solid.topods_shape(),
            TopAbs_EDGE,
            TopAbs_FACE,
            edge_face_map
        )

        adjacent_faces = []
        edge_shape = self.edge.topods_edge()

        if edge_face_map.Contains(edge_shape):
            face_list = edge_face_map.FindFromKey(edge_shape)
            # Use list iteration approach that works with TopTools_ListOfShape
            try:
                iterator = face_list.First()
                while iterator.More():
                    face_shape = iterator.Value()
                    # Import Face class here to avoid circular imports
                    from pyocc.face import Face
                    adjacent_faces.append(Face(face_shape))
                    iterator.Next()
            except:
                # Fallback: try converting to Python list
                try:
                    faces_as_list = list(face_list)
                    for face_shape in faces_as_list:
                        from pyocc.face import Face
                        adjacent_faces.append(Face(face_shape))
                except:
                    pass

        self._adjacent_faces = adjacent_faces
        return self._adjacent_faces

    def classify_convexity(self, num_samples=5):
        """
        Classify the convexity of the edge based on adjacent faces.

        Args:
            num_samples: Number of sample points along the edge to analyze

        Returns:
            EdgeConvexity enum value
        """
        adjacent_faces = self.get_adjacent_faces()

        if len(adjacent_faces) != 2:
            # Edge is either boundary (1 face) or non-manifold (>2 faces)
            return EdgeConvexity.UNDEFINED

        face1, face2 = adjacent_faces[0], adjacent_faces[1]

        # Sample points along the edge and check convexity at each point
        convexity_votes = []

        for i in range(num_samples):
            u = i / (num_samples - 1) if num_samples > 1 else 0.5

            try:
                convexity = self._classify_convexity_at_parameter(face1, face2, u)
                if convexity != EdgeConvexity.UNDEFINED:
                    convexity_votes.append(convexity)
            except Exception as e:
                logging.debug(f"Failed to classify convexity at u={u}: {e}")
                continue

        if not convexity_votes:
            return EdgeConvexity.UNDEFINED

        # Take the most common vote
        from collections import Counter
        vote_counts = Counter(convexity_votes)
        return vote_counts.most_common(1)[0][0]

    def _classify_convexity_at_parameter(self, face1, face2, u):
        """
        Classify convexity at a specific parameter along the edge.

        Args:
            face1, face2: The two adjacent faces
            u: Parameter along edge (0 to 1)

        Returns:
            EdgeConvexity enum value
        """
        # Get point and tangent on edge
        edge_point = self.edge.point(u)
        edge_tangent = self.edge.tangent(u)

        # Get normals from both faces at the edge point
        try:
            # Project edge point onto each face to get UV parameters
            uv1 = self._project_point_to_face(edge_point, face1)
            uv2 = self._project_point_to_face(edge_point, face2)

            if uv1 is None or uv2 is None:
                return EdgeConvexity.UNDEFINED

            normal1 = face1.normal(uv1)
            normal2 = face2.normal(uv2)

            # Calculate the dihedral angle between the faces
            # The cross product of the normals gives us information about the angle
            cross_product = np.cross(normal1, normal2)

            # Project cross product onto edge tangent to determine convexity
            # If cross product aligns with edge tangent: convex
            # If cross product opposes edge tangent: concave
            # If cross product is perpendicular: smooth/tangent

            dot_product = np.dot(cross_product, edge_tangent)
            cross_magnitude = np.linalg.norm(cross_product)

            # Normalize the dot product
            if cross_magnitude < 1e-10:
                # Normals are parallel - faces are smooth
                return EdgeConvexity.SMOOTH

            normalized_dot = dot_product / cross_magnitude

            # Threshold for determining smoothness
            smooth_threshold = 0.1  # About 6 degrees

            if abs(normalized_dot) < smooth_threshold:
                return EdgeConvexity.SMOOTH
            elif normalized_dot > 0:
                return EdgeConvexity.CONVEX
            else:
                return EdgeConvexity.CONCAVE

        except Exception as e:
            logging.debug(f"Error in convexity classification: {e}")
            return EdgeConvexity.UNDEFINED

    def _project_point_to_face(self, point, face):
        """
        Project a 3D point onto a face to get UV parameters.

        Args:
            point: 3D point as numpy array
            face: pyocc.Face object

        Returns:
            2D UV parameters as numpy array or None if projection fails
        """
        try:
            # Get the surface from the face
            surface = BRep_Tool.Surface(face.topods_face())

            # Create OCC point
            gp_point = gp_Pnt(float(point[0]), float(point[1]), float(point[2]))

            # Project point onto surface
            projector = GeomAPI_ProjectPointOnSurf(gp_point, surface)

            if projector.NbPoints() > 0:
                u, v = projector.LowerDistanceParameters()
                return np.array([u, v])
            else:
                return None

        except Exception as e:
            logging.debug(f"Point projection failed: {e}")
            return None

    def sample_geometric_data(self, num_samples=10):
        """
        Sample geometric data along the edge.

        Args:
            num_samples: Number of sample points along the edge

        Returns:
            Dictionary containing:
                - 'points': Array of 3D points along the edge
                - 'tangents': Array of tangent vectors along the edge
                - 'parameters': Array of parameter values (0 to 1)
                - 'normals_face1': Array of normals from first adjacent face (if available)
                - 'normals_face2': Array of normals from second adjacent face (if available)
                - 'convexity': Overall edge convexity classification
        """
        parameters = np.linspace(0, 1, num_samples)
        points = np.zeros((num_samples, 3))
        tangents = np.zeros((num_samples, 3))

        # Sample points and tangents along the edge
        for i, u in enumerate(parameters):
            points[i] = self.edge.point(u)
            tangents[i] = self.edge.tangent(u)

        result = {
            'points': points,
            'tangents': tangents,
            'parameters': parameters,
            'convexity': self.classify_convexity(num_samples=min(num_samples, 5))
        }

        # Add face normals if adjacent faces are available
        adjacent_faces = self.get_adjacent_faces()

        if len(adjacent_faces) >= 1:
            normals_face1 = np.zeros((num_samples, 3))
            for i, point in enumerate(points):
                uv = self._project_point_to_face(point, adjacent_faces[0])
                if uv is not None:
                    try:
                        normals_face1[i] = adjacent_faces[0].normal(uv)
                    except:
                        normals_face1[i] = np.array([0, 0, 1])  # Default normal
                else:
                    normals_face1[i] = np.array([0, 0, 1])
            result['normals_face1'] = normals_face1

        if len(adjacent_faces) >= 2:
            normals_face2 = np.zeros((num_samples, 3))
            for i, point in enumerate(points):
                uv = self._project_point_to_face(point, adjacent_faces[1])
                if uv is not None:
                    try:
                        normals_face2[i] = adjacent_faces[1].normal(uv)
                    except:
                        normals_face2[i] = np.array([0, 0, 1])  # Default normal
                else:
                    normals_face2[i] = np.array([0, 0, 1])
            result['normals_face2'] = normals_face2

        return result

    def get_curvature_analysis(self, num_samples=10):
        """
        Analyze curvature properties along the edge.

        Args:
            num_samples: Number of sample points for analysis

        Returns:
            Dictionary containing curvature information:
                - 'parameters': Parameter values along edge
                - 'curvatures': Curvature values at each parameter
                - 'max_curvature': Maximum curvature along edge
                - 'min_curvature': Minimum curvature along edge
        """
        curve_adaptor = self._get_curve_adaptor()
        parameters = np.linspace(0, 1, num_samples)
        curvatures = np.zeros(num_samples)

        bounds = self.edge.u_bounds()

        for i, u in enumerate(parameters):
            param = bounds.interpolate(u)

            try:
                # Create curve properties object
                props = GeomLProp_CLProps(curve_adaptor, param, 2, precision_Confusion())

                if props.IsTangentDefined():
                    curvatures[i] = props.Curvature()
                else:
                    curvatures[i] = 0.0

            except:
                curvatures[i] = 0.0

        return {
            'parameters': parameters,
            'curvatures': curvatures,
            'max_curvature': np.max(curvatures),
            'min_curvature': np.min(curvatures)
        }

    def is_sharp_edge(self, angle_threshold_degrees=30):
        """
        Determine if this is a sharp edge based on dihedral angle.

        Args:
            angle_threshold_degrees: Angle threshold in degrees for considering an edge sharp

        Returns:
            True if the edge is considered sharp
        """
        convexity = self.classify_convexity()

        if convexity == EdgeConvexity.SMOOTH:
            return False
        elif convexity in [EdgeConvexity.CONVEX, EdgeConvexity.CONCAVE]:
            # Could implement actual angle measurement here
            # For now, non-smooth edges are considered sharp
            return True
        else:
            return False  # Undefined edges are not considered sharp