"""
Gesture recognition engine.

Classifies the current hand pose into one of:
  IDLE, DRAWING, ROTATING, MOVING, RESET

Uses finger extension states derived from MediaPipe landmarks.
"""

import numpy as np


class GestureEngine:
    """Classifies hand gestures from 21-point landmark arrays."""

    # Landmark indices
    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    INDEX_MCP = 5
    MIDDLE_TIP = 12
    MIDDLE_MCP = 9
    RING_TIP = 16
    RING_MCP = 13
    PINKY_TIP = 20
    PINKY_MCP = 17
    THUMB_IP = 3
    INDEX_PIP = 6
    MIDDLE_PIP = 10
    RING_PIP = 14
    PINKY_PIP = 18

    def __init__(self):
        self._prev_gesture = "IDLE"
        self._gesture_frames = 0
        self._stability_threshold = 3  # Frames before switching gesture

    def classify(self, landmarks):
        """
        Classify the current hand gesture.

        Parameters
        ----------
        landmarks : np.ndarray
            Shape (21, 3) normalized landmarks.

        Returns
        -------
        str
            One of: "DRAWING", "ROTATING", "MOVING", "RESET", "IDLE"
        """
        fingers = self._get_finger_states(landmarks)
        # fingers = [thumb, index, middle, ring, pinky]
        # True = extended, False = curled

        raw_gesture = self._classify_raw(fingers, landmarks)

        # Stabilize — require N consecutive frames of the same gesture
        if raw_gesture == self._prev_gesture:
            self._gesture_frames += 1
        else:
            self._gesture_frames = 1
            self._prev_gesture = raw_gesture

        if self._gesture_frames >= self._stability_threshold:
            return raw_gesture

        # Return previous stable gesture during transition
        return self._prev_gesture

    def _classify_raw(self, fingers, landmarks):
        """Classify without stabilization."""
        thumb, index, middle, ring, pinky = fingers

        # DRAWING: Only index finger extended
        if index and not middle and not ring and not pinky:
            return "DRAWING"

        # ROTATING: All fingers extended (open palm)
        if index and middle and ring and pinky:
            return "ROTATING"

        # MOVING: Thumb and index close together (pinch)
        thumb_tip = landmarks[self.THUMB_TIP]
        index_tip = landmarks[self.INDEX_TIP]
        pinch_dist = np.linalg.norm(thumb_tip - index_tip)
        if pinch_dist < 0.05 and not middle and not ring and not pinky:
            return "MOVING"

        # RESET: Index and middle extended, others curled (peace sign)
        if index and middle and not ring and not pinky:
            return "RESET"

        return "IDLE"

    def _get_finger_states(self, landmarks):
        """
        Determine which fingers are extended.

        Returns
        -------
        list of bool
            [thumb, index, middle, ring, pinky] — True = extended
        """
        # Thumb: compare tip x vs IP x (accounts for left/right hand)
        # Use the wrist-to-index_mcp direction to determine hand orientation
        wrist = landmarks[self.WRIST]
        index_mcp = landmarks[self.INDEX_MCP]
        hand_dir = index_mcp[0] - wrist[0]

        if hand_dir > 0:
            # Right hand: thumb extended if tip.x > ip.x
            thumb_extended = landmarks[self.THUMB_TIP][0] > landmarks[self.THUMB_IP][0]
        else:
            thumb_extended = landmarks[self.THUMB_TIP][0] < landmarks[self.THUMB_IP][0]

        # Other fingers: extended if tip.y < pip.y (higher on screen = lower y)
        index_extended = landmarks[self.INDEX_TIP][1] < landmarks[self.INDEX_PIP][1]
        middle_extended = landmarks[self.MIDDLE_TIP][1] < landmarks[self.MIDDLE_PIP][1]
        ring_extended = landmarks[self.RING_TIP][1] < landmarks[self.RING_PIP][1]
        pinky_extended = landmarks[self.PINKY_TIP][1] < landmarks[self.PINKY_PIP][1]

        return [thumb_extended, index_extended, middle_extended, ring_extended, pinky_extended]
