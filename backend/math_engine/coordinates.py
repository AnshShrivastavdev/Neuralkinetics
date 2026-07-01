"""
Coordinate mapping — converts normalized MediaPipe landmarks
to pixel and world coordinates, with jitter smoothing.

Also provides palm normal extraction and pinch position calculation.
"""

import numpy as np


class CoordinateMapper:
    """Maps MediaPipe normalized coords to pixel/world space."""

    def __init__(self, smoothing_factor=0.4):
        """
        Parameters
        ----------
        smoothing_factor : float
            Exponential moving average factor (0 = no smoothing, 1 = max).
        """
        self.alpha = 1.0 - smoothing_factor
        self._prev_points = {}
        self._prev_normal = None

    def to_pixels(self, landmarks, width, height):
        """
        Convert normalized (x, y, z) landmarks to pixel coordinates.

        Parameters
        ----------
        landmarks : np.ndarray
            Shape (21, 3) normalized landmarks.
        width, height : int
            Frame dimensions.

        Returns
        -------
        np.ndarray
            Shape (21, 2) pixel coordinates with EMA smoothing.
        """
        raw = landmarks[:, :2] * np.array([width, height], dtype=np.float32)

        smoothed = np.empty_like(raw)
        for i, pt in enumerate(raw):
            if i in self._prev_points:
                smoothed[i] = self.alpha * pt + (1 - self.alpha) * self._prev_points[i]
            else:
                smoothed[i] = pt
            self._prev_points[i] = smoothed[i].copy()

        return smoothed

    def get_palm_normal(self, landmarks):
        """
        Compute the palm normal vector from wrist, index MCP, and pinky MCP.

        Used for rotation — changes in normal direction map to rotation.

        Parameters
        ----------
        landmarks : np.ndarray
            Shape (21, 3) normalized landmarks.

        Returns
        -------
        np.ndarray
            Shape (3,) normalized palm normal vector, smoothed.
        """
        wrist = landmarks[0]
        index_mcp = landmarks[5]
        pinky_mcp = landmarks[17]

        v1 = index_mcp - wrist
        v2 = pinky_mcp - wrist
        normal = np.cross(v1, v2)

        norm = np.linalg.norm(normal)
        if norm > 1e-6:
            normal = normal / norm

        # Smooth the normal vector
        if self._prev_normal is not None:
            normal = self.alpha * normal + (1 - self.alpha) * self._prev_normal
            norm = np.linalg.norm(normal)
            if norm > 1e-6:
                normal = normal / norm

        self._prev_normal = normal.copy()
        return normal

    def get_pinch_position(self, landmarks):
        """
        Get the midpoint between thumb tip and index tip (pinch center).

        Used for translation in MOVING mode.

        Parameters
        ----------
        landmarks : np.ndarray
            Shape (21, 3) normalized landmarks.

        Returns
        -------
        np.ndarray
            Shape (3,) midpoint in normalized coordinates.
        """
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        return (thumb_tip + index_tip) / 2.0

    def reset(self):
        """Clear smoothing state."""
        self._prev_points.clear()
        self._prev_normal = None
