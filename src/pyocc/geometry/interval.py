"""
1D Interval representation used for parameter ranges and geometric bounds.
"""

import math


class Interval:
    """
    Class for representing a 1D interval [a, b].
    This class is used throughout the geometry module for representing parameter domains,
    coordinate ranges, and other 1D ranges.
    """

    def __init__(self, a=0.0, b=0.0):
        """
        Initialize a 1D interval with ordered endpoints.
        Args:
            a: First endpoint of interval
            b: Second endpoint of interval
        """
        # Always ensure the interval is ordered
        if a <= b:
            self._a = a
            self._b = b
        else:
            self._a = b
            self._b = a

    @classmethod
    def invalid(cls):
        """Returns an invalid interval (represents an uninitialized state)."""
        invalid_interval = cls()
        invalid_interval._a = float("inf")
        invalid_interval._b = float("-inf")
        return invalid_interval

    def is_invalid(self):
        """
        Check if the interval is invalid (represents an uninitialized state).
        An invalid interval is one where b < a.
        Returns:
            bool: True if invalid, False if valid
        """
        return self._b < self._a

    def is_valid(self):
        """Check if the interval is valid (a <= b)."""
        return self._a <= self._b

    @property
    def a(self):
        """Get the lower bound of the interval."""
        return self._a

    @property
    def b(self):
        """Get the upper bound of the interval."""
        return self._b

    def length(self):
        """Return the length (width) of the interval."""
        return self._b - self._a

    def middle(self):
        """Return the midpoint of the interval."""
        return 0.5 * (self._a + self._b)

    def normalize(self, value):
        """
        Normalize a value to the parameter range [0,1] within this interval.
        Args:
            value: Value to normalize
        Returns:
            Normalized parameter value (0 at lower bound, 1 at upper bound)
        """
        if self.length() < 1e-10:
            return 0.0  # Avoid division by near-zero
        return (value - self._a) / (self._b - self._a)

    def interpolate(self, t):
        """
        Linearly interpolate within the interval.
        Args:
            t: Interpolation parameter (0 -> a, 1 -> b)
        Returns:
            Interpolated value
        """
        return (1 - t) * self._a + t * self._b

    def offset(self, dist):
        """
        Expand or shrink the interval by a distance on both sides.
        Args:
            dist: Distance to offset (positive expands, negative shrinks)
        Returns:
            New offset interval
        """
        return Interval(self._a - dist, self._b + dist)

    def contains_value(self, value, tol=1e-8):
        """
        Check if a value is contained in the interval (with tolerance).
        Args:
            value: Value to check
            tol: Tolerance for the containment check
        Returns:
            True if value is in [a-tol, b+tol], False otherwise
        """
        return (value >= (self._a - tol)) and (value <= (self._b + tol))

    def contains_interval(self, interval, tol=1e-8):
        """
        Check if another interval is fully contained in this interval.
        Args:
            interval: Interval to check for containment
            tol: Tolerance for the containment check
        Returns:
            True if the other interval is fully contained, False otherwise
        """
        return self.contains_value(interval.a, tol) and self.contains_value(interval.b, tol)

    def encompass_value(self, value):
        """
        Expand the interval (if necessary) to include the given value.
        Args:
            value: Value to encompass
        """
        self._a = min(self._a, value)
        self._b = max(self._b, value)

    def encompass_interval(self, interval):
        """
        Expand the interval (if necessary) to encompass another interval.
        Args:
            interval: Interval to encompass
        """
        if interval.is_valid():
            self.encompass_value(interval.a)
            self.encompass_value(interval.b)

    def __str__(self):
        """String representation of the interval."""
        return f"[{self._a}, {self._b}]"

    def __eq__(self, other):
        """Check if two intervals are equal."""
        if not isinstance(other, Interval):
            return False
        return math.isclose(self._a, other.a) and math.isclose(self._b, other.b)
