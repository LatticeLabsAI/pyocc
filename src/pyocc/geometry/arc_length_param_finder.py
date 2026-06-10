"""
Tools for finding an arc-length parameterization from an edge.

This module provides functionality to compute parameter values along curves
that provide equal arc-length spacing, which is useful for uniform sampling
along geometrically complex curves.
"""

from typing import List

import numpy as np


class ArcLengthParamFinder:
    """
    A class for finding arc-length parameterizations of curves.

    This class takes a curve (as an Edge) or precomputed point/parameter data
    and provides methods to find parameter values that give equal arc-length
    spacing along the curve.
    """

    def __init__(
        self,
        edge_or_points=None,
        us=None,
        edge=None,
        points=None,
        num_arc_length_samples=1000,
        tolerance=1e-6,
    ):
        """
        Create a class to generate arc-length parameters.

        Args:
            edge_or_points: Can be either an Edge object or point samples array (first positional argument)
            us (list or np.array): u parameters on the curve corresponding to points
            edge (pyocc.edge.Edge): An edge to sample from (keyword argument)
            points (list or np.array): Point samples on the curve (Nx3 array, keyword argument)
            num_arc_length_samples (int): Number of samples to use in the calculation
            tolerance (float): Tolerance for geometric calculations
        """
        # Handle backward compatibility: if first argument is provided
        if edge_or_points is not None:
            if hasattr(edge_or_points, "point"):  # Looks like an Edge object
                edge = edge_or_points
            else:  # Assume it's points
                points = edge_or_points

        self.tolerance = tolerance
        self.good = True
        self.points = None
        self.us = None

        if edge is not None:
            # For an edge we can sample points directly
            self._generate_data_from_edge(edge, num_arc_length_samples)
        else:
            # This code could be expanded to sample from surface iso-parametric lines
            if points is None or us is None:
                raise ValueError(
                    "Either edge must be provided, or both points and us must be provided"
                )

            self.points = np.array(points) if not isinstance(points, np.ndarray) else points
            self.us = np.array(us) if not isinstance(us, np.ndarray) else us

            if len(self.points) != len(self.us):
                raise ValueError("points and us must have the same length")

    def find_arc_length_parameters(self, num_samples: int) -> List[float]:
        """
        Find a list of u parameters which provides equal arc length
        spacing for the given points and us.

        Args:
            num_samples (int): Number of equally spaced arc-length parameters to return

        Returns:
            List[float]: Parameter values that give equal arc-length spacing
        """
        if not self.good:
            return []

        if num_samples < 2:
            raise ValueError("num_samples must be at least 2")

        if len(self.points) < 2:
            raise ValueError("Need at least 2 points for arc length parameterization")

        if len(self.us) != len(self.points):
            raise ValueError("us and points must have the same length")

        # Find the arc lengths between consecutive sample points using vectorized operations
        if len(self.points) < 2:
            raise ValueError("Need at least 2 points for arc length parameterization")

        # Vectorized distance calculation for better performance
        point_diffs = self.points[1:] - self.points[:-1]
        lengths = np.linalg.norm(point_diffs, axis=1)
        total_length = np.sum(lengths)

        if total_length <= 0.0:
            # Degenerate case - all points are the same
            return [self.us[0]] * num_samples

        # Find the cumulative arc length fractions using vectorized operations
        cumulative_lengths = np.concatenate(([0.0], np.cumsum(lengths)))
        arc_length_fraction = cumulative_lengths / total_length

        # Build the arc-length parameterization using optimized binary search
        arc_length_params = []

        for i in range(num_samples):
            desired_arc_length_fraction = i / (num_samples - 1)

            # Use binary search to find the correct span (much faster for large datasets)
            arc_length_index = np.searchsorted(arc_length_fraction, desired_arc_length_fraction)

            # Handle edge cases
            if arc_length_index == 0:
                # At the very beginning
                u_param = self.us[0]
            elif arc_length_index >= len(arc_length_fraction):
                # At the very end
                u_param = self.us[-1]
            else:
                # Normal interpolation case
                arc_length_index -= (
                    1  # searchsorted gives us the insertion point, we want the left boundary
                )

                u_low = self.us[arc_length_index]
                u_high = self.us[arc_length_index + 1]
                frac_low = arc_length_fraction[arc_length_index]
                frac_high = arc_length_fraction[arc_length_index + 1]

                # Interpolate to find the parameter
                d_frac = frac_high - frac_low
                if abs(d_frac) <= 1e-12:
                    u_param = u_low
                else:
                    position_in_interval = (desired_arc_length_fraction - frac_low) / d_frac
                    position_in_interval = np.clip(position_in_interval, 0.0, 1.0)  # Clamp to [0,1]
                    u_param = u_low + position_in_interval * (
                        u_high - u_low
                    )  # Direct interpolation (faster)

            arc_length_params.append(u_param)

        return arc_length_params

    def _generate_data_from_edge(self, edge, num_points_arclength: int):
        """
        Generate point and parameter data by sampling an edge.

        Args:
            edge: The edge to sample from
            num_points_arclength (int): Number of points to sample
        """
        try:
            # Edge.point() expects normalized parameters [0,1]
            # so we work with normalized parameters throughout
            self.points = []
            self.us = []

            for i in range(num_points_arclength):
                # Generate normalized parameter u ∈ [0,1]
                u = i / (num_points_arclength - 1) if num_points_arclength > 1 else 0.0
                point = edge.point(u)  # Edge.point handles the conversion internally
                self.points.append(point)
                self.us.append(u)  # Store normalized parameter

            self.points = np.array(self.points)
            self.us = np.array(self.us)

        except Exception:
            self.good = False
            self.points = None
            self.us = None

    def _check_non_decreasing(self, us: List[float]) -> bool:
        """
        Check if a list of parameters is non-decreasing.

        Args:
            us (List[float]): List of parameter values

        Returns:
            bool: True if non-decreasing, False otherwise
        """
        if len(us) < 2:
            return True

        for i in range(1, len(us)):
            if us[i] < us[i - 1]:
                return False
        return True

    @property
    def is_valid(self) -> bool:
        """
        Check if the arc length parameter finder is in a valid state.

        Returns:
            bool: True if valid, False otherwise
        """
        return self.good and self.points is not None and self.us is not None

    def total_length(self) -> float:
        """
        Calculate the total arc length of the curve.

        Returns:
            float: Total arc length
        """
        if not self.is_valid or len(self.points) < 2:
            return 0.0

        point_diffs = self.points[1:] - self.points[:-1]
        lengths = np.linalg.norm(point_diffs, axis=1)
        return np.sum(lengths)

    def parameter_to_arc_length(self, parameter: float) -> float:
        """
        Convert a parameter value to arc length.

        Args:
            parameter (float): Parameter value

        Returns:
            float: Arc length at the given parameter
        """
        if not self.is_valid or len(self.points) < 2:
            return 0.0

        # Find the parameter position in our sampled data
        if parameter <= self.us[0]:
            return 0.0
        if parameter >= self.us[-1]:
            return self.total_length()

        # Find the segment containing the parameter
        idx = np.searchsorted(self.us, parameter)
        if idx >= len(self.us):
            return self.total_length()

        if idx == 0:
            return 0.0

        # Interpolate within the segment
        u_low = self.us[idx - 1]
        u_high = self.us[idx]

        if abs(u_high - u_low) < 1e-12:
            # Degenerate case
            t = 0.0
        else:
            t = (parameter - u_low) / (u_high - u_low)
            t = np.clip(t, 0.0, 1.0)

        # Calculate arc length up to idx-1
        if idx > 1:
            point_diffs = self.points[1:idx] - self.points[: idx - 1]
            lengths = np.linalg.norm(point_diffs, axis=1)
            arc_length_to_segment = np.sum(lengths)
        else:
            arc_length_to_segment = 0.0

        # Add interpolated length within the segment
        if idx < len(self.points):
            segment_vec = self.points[idx] - self.points[idx - 1]
            segment_length = np.linalg.norm(segment_vec)
            arc_length_to_segment += t * segment_length

        return arc_length_to_segment

    def arc_length_to_parameter(self, arc_length: float) -> float:
        """
        Convert an arc length value to parameter.

        Args:
            arc_length (float): Arc length value

        Returns:
            float: Parameter value at the given arc length
        """
        if not self.is_valid or len(self.points) < 2:
            return 0.0 if len(self.us) > 0 else 0.0

        total_len = self.total_length()

        if arc_length <= 0.0:
            return self.us[0]
        if arc_length >= total_len:
            return self.us[-1]

        # Calculate cumulative arc lengths
        point_diffs = self.points[1:] - self.points[:-1]
        lengths = np.linalg.norm(point_diffs, axis=1)
        cumulative_lengths = np.concatenate(([0.0], np.cumsum(lengths)))

        # Find the segment containing the arc length
        idx = np.searchsorted(cumulative_lengths, arc_length)

        if idx >= len(cumulative_lengths):
            return self.us[-1]
        if idx == 0:
            return self.us[0]

        # Interpolate within the segment
        arc_low = cumulative_lengths[idx - 1]
        arc_high = cumulative_lengths[idx]

        if abs(arc_high - arc_low) < 1e-12:
            t = 0.0
        else:
            t = (arc_length - arc_low) / (arc_high - arc_low)
            t = np.clip(t, 0.0, 1.0)

        u_low = self.us[idx - 1]
        u_high = self.us[idx]

        return u_low + t * (u_high - u_low)

    def uniform_arc_length_parameters(self, num_samples: int) -> List[float]:
        """
        Generate parameter values that give uniform arc length spacing.

        Args:
            num_samples (int): Number of samples to generate

        Returns:
            List[float]: Parameter values with uniform arc length spacing
        """
        if num_samples < 1:
            return []
        if num_samples == 1:
            return [self.us[0] if len(self.us) > 0 else 0.0]

        total_len = self.total_length()
        arc_lengths = [i * total_len / (num_samples - 1) for i in range(num_samples)]

        return [self.arc_length_to_parameter(arc_len) for arc_len in arc_lengths]
