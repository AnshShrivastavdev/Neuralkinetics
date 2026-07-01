"""
Shape classifier — classifies a 2D polygon into a known primitive
or returns 'freeform' for arbitrary shapes.

All shapes the user draws are supported:
  - Known primitives: triangle, square/rectangle, circle
  - Everything else: extruded as a freeform 3D polygon
"""

import numpy as np


class ShapeClassifier:
    """Classifies simplified polygon vertices into shape types."""

    def classify(self, vertices):
        """
        Classify a polygon.

        Parameters
        ----------
        vertices : np.ndarray
            Shape (N, 2) simplified polygon vertices.

        Returns
        -------
        str
            One of: "triangle", "square", "circle", "freeform"
        """
        n = len(vertices)

        if n < 3:
            return "freeform"

        # Check circularity first (works regardless of vertex count)
        if self._is_circle(vertices):
            return "circle"

        if n == 3:
            return "triangle"

        if n == 4 and self._is_rectangular(vertices):
            return "square"

        # Any other shape → freeform extrusion
        return "freeform"

    def _is_circle(self, vertices, threshold=0.82):
        """
        Test if the polygon is approximately circular.

        Compares the ratio of area to the area of the bounding circle.
        A perfect circle has ratio 1.0.
        """
        centroid = np.mean(vertices, axis=0)
        distances = np.linalg.norm(vertices - centroid, axis=1)

        mean_dist = np.mean(distances)
        if mean_dist < 1e-6:
            return False

        # Coefficient of variation of distances (lower = more circular)
        cv = np.std(distances) / mean_dist

        # Also check that we have enough points (circles produce many)
        return cv < (1 - threshold) and len(vertices) >= 6

    def _is_rectangular(self, vertices):
        """
        Test if a 4-vertex polygon has approximately 90° angles.
        """
        angles = []
        n = len(vertices)

        for i in range(n):
            p1 = vertices[(i - 1) % n]
            p2 = vertices[i]
            p3 = vertices[(i + 1) % n]

            v1 = p1 - p2
            v2 = p3 - p2

            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
            angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
            angles.append(angle)

        # All angles should be close to 90°
        return all(abs(a - 90) < 25 for a in angles)

    def get_label(self, shape_name):
        """Get a human-readable label for the 3D output."""
        labels = {
            "triangle": "Pyramid",
            "square": "Cube",
            "circle": "Sphere",
            "freeform": "Extruded Shape",
        }
        return labels.get(shape_name, "3D Object")
