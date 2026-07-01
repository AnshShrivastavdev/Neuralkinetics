"""
Polygon builder — accumulates index finger trail points,
detects polygon closure, simplifies with Ramer-Douglas-Peucker.
"""

import numpy as np


class PolygonBuilder:
    """Collects drawing points and detects shape closure."""

    def __init__(self, closure_threshold=30.0, min_points=10):
        """
        Parameters
        ----------
        closure_threshold : float
            Maximum pixel distance between start and current point
            to consider the polygon closed.
        min_points : int
            Minimum number of points before closure detection activates.
        """
        self.closure_threshold = closure_threshold
        self.min_points = min_points
        self._trail = []

    def add_point(self, point):
        """
        Add a point to the trail.

        Parameters
        ----------
        point : np.ndarray
            Shape (2,) pixel coordinate [x, y].
        """
        pt = np.array(point[:2], dtype=np.float64)

        # Skip if too close to last point (reduces noise)
        if len(self._trail) > 0:
            dist = np.linalg.norm(pt - self._trail[-1])
            if dist < 5.0:
                return

        self._trail.append(pt)

    def is_closed(self):
        """Check if the polygon is closed (start ≈ end)."""
        if len(self._trail) < self.min_points:
            return False

        start = self._trail[0]
        end = self._trail[-1]
        dist = np.linalg.norm(end - start)
        return dist < self.closure_threshold

    def get_trail(self):
        """Get the raw trail points."""
        return self._trail

    def get_polygon(self):
        """
        Get simplified polygon vertices.

        Returns
        -------
        np.ndarray
            Shape (N, 2) simplified polygon vertices.
        """
        if len(self._trail) < 3:
            return np.array(self._trail)

        points = np.array(self._trail, dtype=np.float64)
        simplified = self._rdp_simplify(points, epsilon=12.0)
        return simplified

    def reset(self):
        """Clear all trail points."""
        self._trail = []

    @staticmethod
    def _rdp_simplify(points, epsilon):
        """
        Ramer-Douglas-Peucker line simplification.

        Parameters
        ----------
        points : np.ndarray
            Shape (N, 2) points.
        epsilon : float
            Maximum perpendicular distance threshold.

        Returns
        -------
        np.ndarray
            Simplified points.
        """
        if len(points) <= 2:
            return points

        # Find the point farthest from the line between first and last
        start = points[0]
        end = points[-1]
        line_vec = end - start
        line_len = np.linalg.norm(line_vec)

        if line_len < 1e-10:
            # All points are the same
            return points[[0]]

        line_unit = line_vec / line_len

        # Perpendicular distances
        vecs = points - start
        projections = np.dot(vecs, line_unit)
        closest_points = start + np.outer(projections, line_unit)
        distances = np.linalg.norm(points - closest_points, axis=1)

        max_idx = np.argmax(distances)
        max_dist = distances[max_idx]

        if max_dist > epsilon:
            # Recursively simplify both halves
            left = PolygonBuilder._rdp_simplify(points[: max_idx + 1], epsilon)
            right = PolygonBuilder._rdp_simplify(points[max_idx:], epsilon)
            return np.vstack([left[:-1], right])
        else:
            return points[[0, -1]]
