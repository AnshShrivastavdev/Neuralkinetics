"""
OpenCV camera capture — main event loop.
Decoupled multi-threaded version: processes frames in a background thread and stores the latest frame bytes.
Supports multi-hand dual-gesture processing, including two-hand pinch-to-scale.
"""

import cv2
import numpy as np


class CameraCapture:
    """Manages webcam capture, real-time pipeline execution, and frame storage."""

    def __init__(self, camera_id=0, width=640, height=480):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.is_running = False
        self.latest_frame_bytes = None

    def run(
        self,
        tracker,
        gesture_engine,
        coord_mapper,
        polygon_builder,
        shape_classifier,
        mesh_builder,
        scene_renderer,
    ):
        """
        Main camera processing thread loop. Continuously captures, processes,
        and saves the latest frame bytes to `self.latest_frame_bytes`.
        """
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not cap.isOpened():
            print(f"[NeuralKinetics] Cannot open camera {self.camera_id}")
            self.is_running = False
            return

        print("[NeuralKinetics] Camera processing thread started.")
        self.is_running = True

        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    continue

                # Mirror the frame for natural interaction
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                # --- Stage 1: Hand tracking (detect up to 2 hands) ---
                hands_landmarks = tracker.detect_all(frame)

                active_gestures = []
                has_rotating = False
                has_moving = False
                moving_pinches = []

                if hands_landmarks:
                    # First pass: classify gestures and retrieve pinch coordinates
                    hand_info_list = []
                    for landmarks in hands_landmarks:
                        gesture = gesture_engine.classify(landmarks)
                        active_gestures.append(gesture)

                        pixel_coords = coord_mapper.to_pixels(landmarks, w, h)
                        index_tip = pixel_coords[8]  # Index fingertip

                        pinch_pos = None
                        if gesture == "MOVING":
                            pinch_pos = coord_mapper.get_pinch_position(landmarks)
                            moving_pinches.append(pinch_pos)

                        hand_info_list.append({
                            "landmarks": landmarks,
                            "gesture": gesture,
                            "index_tip": index_tip,
                            "pinch_pos": pinch_pos
                        })

                    # Handle two-hand pinch-to-scale (squeeze/expand)
                    is_scaling = False
                    if len(moving_pinches) == 2:
                        is_scaling = True
                        p1, p2 = moving_pinches[0], moving_pinches[1]
                        dist = np.linalg.norm(p1 - p2)
                        if scene_renderer._prev_scale_dist is not None:
                            factor = dist / scene_renderer._prev_scale_dist
                            scene_renderer.scale(factor)
                        scene_renderer._prev_scale_dist = dist
                        
                        active_gestures.append("SCALING")
                        has_moving = True  # Avoid resetting translations
                    else:
                        scene_renderer._prev_scale_dist = None

                    # Second pass: execute action mapping
                    for info in hand_info_list:
                        landmarks = info["landmarks"]
                        gesture = info["gesture"]
                        index_tip = info["index_tip"]
                        pinch_pos = info["pinch_pos"]

                        if gesture == "DRAWING":
                            # Accumulate drawing points
                            polygon_builder.add_point(index_tip)

                            # Draw fingertip indicator
                            cx, cy = int(index_tip[0]), int(index_tip[1])
                            cv2.circle(frame, (cx, cy), 8, (0, 255, 100), -1)
                            cv2.circle(frame, (cx, cy), 12, (0, 255, 100), 2)

                            # Check if polygon closed
                            if polygon_builder.is_closed():
                                vertices = polygon_builder.get_polygon()
                                shape_name = shape_classifier.classify(vertices)
                                mesh = mesh_builder.build(vertices, shape_name)
                                scene_renderer.show(mesh, shape_name)
                                polygon_builder.reset()

                        elif gesture == "ROTATING" and scene_renderer.has_mesh():
                            has_rotating = True
                            wrist_pos = landmarks[0]
                            scene_renderer.rotate(wrist_pos)

                        elif gesture == "MOVING" and scene_renderer.has_mesh():
                            has_moving = True
                            if not is_scaling:  # Translate only if not scaling
                                scene_renderer.translate(pinch_pos)

                        elif gesture == "RESET":
                            scene_renderer.clear()
                            polygon_builder.reset()

                        # Draw hand skeleton
                        tracker.draw_landmarks(frame, landmarks, w, h)

                    # Reset drag/pinch history when gestures are completed
                    if not has_rotating:
                        scene_renderer._prev_normal = None
                    if not has_moving:
                        scene_renderer._prev_pinch = None

                    # Draw the drawing trail if active
                    if "DRAWING" in active_gestures:
                        trail = polygon_builder.get_trail()
                        if len(trail) > 1:
                            pts = np.array(trail, dtype=np.int32)
                            cv2.polylines(frame, [pts], False, (0, 255, 100), 3, cv2.LINE_AA)

                    # --- Stage 3: Render 3D mesh ---
                    if scene_renderer.has_mesh():
                        frame = scene_renderer.render(frame)

                    # Show combined gesture state label
                    combined_gesture = " + ".join(sorted(list(set(active_gestures))))
                    self._draw_status(frame, combined_gesture, polygon_builder, scene_renderer)

                else:
                    # Reset interaction history and render model
                    scene_renderer.reset_interaction_state()
                    if scene_renderer.has_mesh():
                        frame = scene_renderer.render(frame)
                    self._draw_status(frame, "NO_HAND", polygon_builder, scene_renderer)

                # Encode frame to JPEG
                ret_jpeg, buffer = cv2.imencode('.jpg', frame)
                if ret_jpeg:
                    self.latest_frame_bytes = buffer.tobytes()

        finally:
            cap.release()
            scene_renderer.close()
            self.is_running = False
            self.latest_frame_bytes = None
            print("[NeuralKinetics] Camera thread stopped and camera released.")

    def _draw_status(self, frame, gesture, polygon_builder, scene_renderer):
        """Draw status overlay on the camera frame."""
        h, w = frame.shape[:2]

        # Semi-transparent background bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 48), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Gesture state colors
        colors = {
            "DRAWING": (0, 255, 100),
            "ROTATING": (255, 180, 0),
            "MOVING": (0, 180, 255),
            "SCALING": (255, 0, 180),
            "IDLE": (180, 180, 180),
            "RESET": (0, 100, 255),
            "NO_HAND": (100, 100, 100),
        }
        
        # Determine status indicator color
        color = (180, 180, 180)
        for state, state_color in colors.items():
            if state in gesture:
                color = state_color
                break

        cv2.circle(frame, (20, 24), 6, color, -1)
        cv2.putText(
            frame,
            gesture,
            (36, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Point count while drawing
        if "DRAWING" in gesture:
            n = len(polygon_builder.get_trail())
            cv2.putText(
                frame,
                f"Points: {n}",
                (w - 140, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        # Instructions at the bottom
        instructions = {
            "NO_HAND": "Show your hand to begin",
            "IDLE": "Index up to draw | Palm to rotate | Pinch to translate/scale",
            "DRAWING": "Draw a shape | Close shape to convert",
            "ROTATING": "Move palm to rotate object (drag rotation)",
            "MOVING": "Pinch and drag one hand to translate | Pinch both to scale",
            "SCALING": "Pinch both hands and move apart/together to scale",
            "RESET": "Scene cleared",
        }
        
        text = ""
        for state, state_inst in instructions.items():
            if state in gesture:
                text = state_inst
                break
        if not text and "IDLE" not in gesture:
            text = instructions["IDLE"]

        if text:
            cv2.putText(
                frame,
                text,
                (16, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )
