"""
MediaPipe hand landmark detection using the modern Tasks API.
Supports multi-hand tracking.
"""

import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:
    """Detects hand landmarks using MediaPipe Hand Landmarker Tasks API."""

    # MediaPipe hand connections for skeleton drawing
    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),       # Index
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (0, 13), (13, 14), (14, 15), (15, 16),# Ring
        (0, 17), (17, 18), (18, 19), (19, 20),# Pinky
        (5, 9), (9, 13), (13, 17),             # Palm
    ]

    def __init__(self, max_hands=2, min_detection_conf=0.7, min_tracking_conf=0.6):
        # Local model file path
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = os.path.join(backend_dir, "hand_landmarker.task")

        # Download the model file if it is not present
        if not os.path.exists(self.model_path):
            print(f"[NeuralKinetics] Downloading MediaPipe hand landmarker model...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            try:
                urllib.request.urlretrieve(url, self.model_path)
                print(f"[NeuralKinetics] Model downloaded successfully to: {self.model_path}")
            except Exception as e:
                raise RuntimeError(f"Failed to download hand_landmarker.task model: {e}")

        # Initialize the modern Hand Landmarker API
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_conf,
            min_hand_presence_confidence=min_tracking_conf
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect_all(self, frame):
        """
        Detect all hand landmarks in a BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from OpenCV.

        Returns
        -------
        list of np.ndarray
            A list where each item is a shape (21, 3) array of normalized (x, y, z) landmarks.
        """
        # Convert BGR frame to RGB and wrap inside MediaPipe Image object
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Run Hand Landmarker inference
        detection_result = self.detector.detect(mp_image)

        hands_landmarks = []
        if detection_result.hand_landmarks:
            for hand_lms in detection_result.hand_landmarks:
                landmarks = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms],
                    dtype=np.float32,
                )
                hands_landmarks.append(landmarks)

        return hands_landmarks

    def draw_landmarks(self, frame, landmarks, width, height):
        """
        Draw hand skeleton on the frame.
        """
        points = (landmarks[:, :2] * [width, height]).astype(int)

        # Draw skeleton connections
        for start, end in self.CONNECTIONS:
            pt1 = tuple(points[start])
            pt2 = tuple(points[end])
            cv2.line(frame, pt1, pt2, (80, 80, 80), 2, cv2.LINE_AA)

        # Draw landmark joints
        for i, pt in enumerate(points):
            # Highlight key tip landmarks (Thumb, Index, Middle, Ring, Pinky tips)
            color = (255, 255, 255) if i in (4, 8, 12, 16, 20) else (140, 140, 140)
            radius = 5 if i in (4, 8, 12, 16, 20) else 3
            cv2.circle(frame, tuple(pt), radius, color, -1)

    def close(self):
        """Release MediaPipe resources."""
        if self.detector is not None:
            self.detector.close()
