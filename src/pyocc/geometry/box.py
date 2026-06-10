"""
Axis-aligned bounding box implementation.
"""

import numpy as np

from .interval import Interval


class Box:
    """
    Represents a 3D axis-aligned bounding box.
    Used for fast geometric queries and approximations.
    """

    def __init__(self, min_point=None, max_point=None):
        """
        Initialize an axis-aligned bounding box.

        Args:
            min_point: Lower corner of the box (numpy array of 3 coordinates)
            max_point: Upper corner of the box (numpy array of 3 coordinates)
        """
        if min_point is None:
            # Default to an invalid box if no points provided
            self._min = np.array([float("inf"), float("inf"), float("inf")])
            self._max = np.array([float("-inf"), float("-inf"), float("-inf")])
        else:
            # Use provided points, making sure min_point <= max_point componentwise
            self._min = np.minimum(min_point, max_point)
            self._max = np.maximum(min_point, max_point)

    @classmethod
    def from_points(cls, points):
        """
        Create a bounding box that contains all the given points.

        Args:
            points: List or array of points

        Returns:
            Box containing all points
        """
        if not points:
            return cls()  # Return invalid box if no points

        points_array = np.array(points)
        min_point = np.min(points_array, axis=0)
        max_point = np.max(points_array, axis=0)
        return cls(min_point, max_point)

    @classmethod
    def from_intervals(cls, x_interval, y_interval, z_interval):
        """
        Create a bounding box from three intervals.

        Args:
            x_interval: Interval for x-axis
            y_interval: Interval for y-axis
            z_interval: Interval for z-axis

        Returns:
            Box with the given intervals
        """
        min_point = np.array([x_interval.a, y_interval.a, z_interval.a])
        max_point = np.array([x_interval.b, y_interval.b, z_interval.b])
        return cls(min_point, max_point)

    def is_valid(self):
        """Check if this box is valid (non-empty)."""
        return np.all(self._min <= self._max)

    @property
    def min(self):
        """Get the minimum point of the box."""
        return self._min

    @property
    def max(self):
        """Get the maximum point of the box."""
        return self._max

    def __iter__(self):
        """Iterate the per-axis bounds interleaved as min_0, max_0, min_1, max_1, ...

        This lets a 2D parameter box (e.g. a face's UV bounds) be unpacked as
        ``u_min, u_max, v_min, v_max``.
        """
        for lo, hi in zip(self._min, self._max):
            yield lo
            yield hi

    def center(self):
        """Get the center point of the box."""
        return 0.5 * (self._min + self._max)

    def size(self):
        """Get the size of the box as a 3D vector."""
        if not self.is_valid():
            return np.zeros(3)
        return self._max - self._min

    def diagonal_length(self):
        """Get the length of the box diagonal."""
        if not self.is_valid():
            return 0.0
        return np.linalg.norm(self.size())

    def volume(self):
        """Get the volume of the box."""
        if not self.is_valid():
            return 0.0
        size = self.size()
        return size[0] * size[1] * size[2]

    def surface_area(self):
        """Get the surface area of the box."""
        if not self.is_valid():
            return 0.0
        size = self.size()
        return 2.0 * (size[0] * size[1] + size[0] * size[2] + size[1] * size[2])

    def x_interval(self):
        """Get the interval along the x-axis."""
        return Interval(self._min[0], self._max[0])

    def y_interval(self):
        """Get the interval along the y-axis."""
        return Interval(self._min[1], self._max[1])

    def z_interval(self):
        """Get the interval along the z-axis."""
        return Interval(self._min[2], self._max[2])

    def corners(self):
        """
        Get the 8 corners of the box.

        Returns:
            A numpy array of shape (8, 3) containing the 8 corners
        """
        if not self.is_valid():
            return np.zeros((8, 3))

        corners = np.zeros((8, 3))
        # Bottom corners (z=min)
        corners[0] = [self._min[0], self._min[1], self._min[2]]  # min corner
        corners[1] = [self._max[0], self._min[1], self._min[2]]
        corners[2] = [self._max[0], self._max[1], self._min[2]]
        corners[3] = [self._min[0], self._max[1], self._min[2]]

        # Top corners (z=max)
        corners[4] = [self._min[0], self._min[1], self._max[2]]
        corners[5] = [self._max[0], self._min[1], self._max[2]]
        corners[6] = [self._max[0], self._max[1], self._max[2]]  # max corner
        corners[7] = [self._min[0], self._max[1], self._max[2]]

        return corners

    def scale(self, scale_factor):
        """
        Scale the box around its center.

        Args:
            scale_factor: Factor to scale by (can be scalar or 3D vector)

        Returns:
            New scaled box
        """
        if not self.is_valid():
            return Box()

        center = self.center()

        # Handle different scale_factor types
        if isinstance(scale_factor, (int, float)):
            scale_vector = np.array([scale_factor, scale_factor, scale_factor])
        else:
            scale_vector = np.array(scale_factor)

        # Compute half-size and scale it
        half_size = 0.5 * self.size() * scale_vector

        # Create new min/max from center and scaled half-size
        new_min = center - half_size
        new_max = center + half_size

        return Box(new_min, new_max)

    def expand(self, distance):
        """
        Expand the box by a distance in all directions.

        Args:
            distance: Distance to expand by

        Returns:
            New expanded box
        """
        if not self.is_valid():
            return Box()

        offset = np.array([distance, distance, distance])
        return Box(self._min - offset, self._max + offset)

    def contains_point(self, point, tol=1e-8):
        """
        Check if the box contains a point.

        Args:
            point: The point to check
            tol: Tolerance for the containment check

        Returns:
            True if the point is inside or on the box boundary
        """
        if not self.is_valid():
            return False

        pt = np.array(point)
        return np.all(pt >= self._min - tol) and np.all(pt <= self._max + tol)

    def contains_box(self, box, tol=1e-8):
        """
        Check if this box fully contains another box.

        Args:
            box: The box to check
            tol: Tolerance for the containment check

        Returns:
            True if the other box is fully contained
        """
        if not self.is_valid() or not box.is_valid():
            return False

        return np.all(box.min >= self._min - tol) and np.all(box.max <= self._max + tol)

    def intersects(self, box, tol=1e-8):
        """
        Check if this box intersects with another box.

        Args:
            box: The box to check for intersection
            tol: Tolerance for the intersection check

        Returns:
            True if the boxes intersect
        """
        if not self.is_valid() or not box.is_valid():
            return False

        return np.all(self._min <= box.max + tol) and np.all(self._max + tol >= box.min)

    def union(self, box):
        """
        Compute the union of this box with another box.

        Args:
            box: Box to merge with

        Returns:
            New box representing the union
        """
        if not self.is_valid():
            return Box(box.min.copy(), box.max.copy())
        elif not box.is_valid():
            return Box(self._min.copy(), self._max.copy())

        return Box(np.minimum(self._min, box.min), np.maximum(self._max, box.max))

    def intersection(self, box):
        """
        Compute the intersection of this box with another box.

        Args:
            box: Box to intersect with

        Returns:
            New box representing the intersection (may be invalid)
        """
        if not self.is_valid() or not box.is_valid():
            return Box()  # Invalid box

        new_min = np.maximum(self._min, box.min)
        new_max = np.minimum(self._max, box.max)

        # Check if the result is valid (may be empty if boxes don't intersect)
        if np.any(new_min > new_max):
            return Box()  # Invalid box

        return Box(new_min, new_max)

    def closest_point_to(self, point):
        """
        Find the closest point on the box to the given point.

        Args:
            point: The reference point

        Returns:
            The closest point on the box boundary
        """
        if not self.is_valid():
            return np.array([0.0, 0.0, 0.0])

        pt = np.array(point)
        closest = np.clip(pt, self._min, self._max)

        # If the clipped point is the same as the input,
        # the input is inside - find the closest face
        if np.array_equal(closest, pt):
            # Find distance to each face
            dist_to_min = pt - self._min
            dist_to_max = self._max - pt

            # Find the minimum distance and corresponding face
            min_dist_index = np.argmin(np.minimum(dist_to_min, dist_to_max))

            # Create the closest point by modifying just that coordinate
            closest = pt.copy()
            if dist_to_min[min_dist_index] < dist_to_max[min_dist_index]:
                closest[min_dist_index] = self._min[min_dist_index]
            else:
                closest[min_dist_index] = self._max[min_dist_index]

        return closest

    def distance_to_point(self, point):
        """
        Calculate the minimum distance from the box to a point.

        Args:
            point: The reference point

        Returns:
            The minimum distance (0 if the point is inside)
        """
        if not self.is_valid():
            return float("inf")

        # First check if the point is inside the box
        pt = np.array(point)
        if self.contains_point(pt):
            return 0.0

        # Otherwise find distance to closest point on box
        closest = self.closest_point_to(point)
        return np.linalg.norm(np.array(point) - closest)

    def min_x(self):
        """Get the minimum x-coordinate of the box."""
        if not self.is_valid():
            return float("inf")
        return self._min[0]

    def max_x(self):
        """Get the maximum x-coordinate of the box."""
        if not self.is_valid():
            return float("-inf")
        return self._max[0]

    def min_y(self):
        """Get the minimum y-coordinate of the box."""
        if not self.is_valid():
            return float("inf")
        return self._min[1]

    def max_y(self):
        """Get the maximum y-coordinate of the box."""
        if not self.is_valid():
            return float("-inf")
        return self._max[1]

    def min_z(self):
        """Get the minimum z-coordinate of the box."""
        if not self.is_valid():
            return float("inf")
        return self._min[2]

    def max_z(self):
        """Get the maximum z-coordinate of the box."""
        if not self.is_valid():
            return float("-inf")
        return self._max[2]

    def width(self):
        """Get the width (size along x-axis) of the box."""
        if not self.is_valid():
            return 0.0
        return self._max[0] - self._min[0]

    def height(self):
        """Get the height (size along y-axis) of the box."""
        if not self.is_valid():
            return 0.0
        return self._max[1] - self._min[1]

    def depth(self):
        """Get the depth (size along z-axis) of the box."""
        if not self.is_valid():
            return 0.0
        return self._max[2] - self._min[2]

    def __str__(self):
        """Get a string representation of the box."""
        if not self.is_valid():
            return "Box(invalid)"
        return f"Box(min={self._min}, max={self._max})"

    def __eq__(self, other):
        """Check if two boxes are equal."""
        if not isinstance(other, Box):
            return False

        if not self.is_valid() and not other.is_valid():
            return True

        if not self.is_valid() or not other.is_valid():
            return False

        return np.allclose(self._min, other.min) and np.allclose(self._max, other.max)
