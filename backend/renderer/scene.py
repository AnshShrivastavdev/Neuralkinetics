"""
Custom 3D scene renderer built on OpenCV and NumPy.
Projects 3D meshes onto the 2D OpenCV camera frame with lighting,
depth sorting (Painter's algorithm), backface culling, and wireframe highlights.
"""

import cv2
import numpy as np
from math_engine.quaternion import Quaternion
from .primitives import TriangleMesh


class SceneRenderer:
    """
    Manages 3D projection, transformations (rotation, translation),
    and rendering of 3D meshes directly onto OpenCV BGR image frames.
    """

    def __init__(self):
        self._mesh = None
        self._rotation = Quaternion.identity()
        self._translation = np.zeros(3, dtype=np.float64)
        self._scale = 1.0

        # Transformation tracking states
        self._prev_normal = None
        self._prev_pinch = None
        self._prev_scale_dist = None

        # Sensitivity constants
        self._rotation_speed = 3.5
        self._translation_speed = 4.0

    def has_mesh(self):
        """Check if a mesh is currently loaded."""
        return self._mesh is not None

    def show(self, mesh, shape_name="3D Object"):
        """
        Load a mesh and reset transformation parameters.
        """
        self._mesh = mesh
        self._rotation = Quaternion.identity()
        # Start translation at origin
        self._translation = np.zeros(3, dtype=np.float64)
        self._scale = 1.0
        self._prev_normal = None
        self._prev_pinch = None
        self._prev_scale_dist = None
        print(f"[NeuralKinetics] Mesh loaded: {shape_name}")

    def reset_interaction_state(self):
        """Reset historical positions to avoid delta jumps when starting a gesture."""
        self._prev_normal = None
        self._prev_pinch = None
        self._prev_scale_dist = None

    def scale(self, factor):
        """Scale the 3D mesh by a factor."""
        if self._mesh is None:
            return
        # Clip scale between 0.15 and 5.0 to keep it within reasonable bounds
        self._scale = np.clip(self._scale * factor, 0.15, 5.0)

    def rotate(self, hand_position):
        """
        Update accumulated quaternion rotation using drag displacement.
        """
        if self._mesh is None:
            return

        if self._prev_normal is not None:
            # Calculate hand coordinate displacement
            delta = (hand_position - self._prev_normal) * self._rotation_speed
            
            # X movement rotates around Y axis (yaw)
            # Y movement rotates around X axis (pitch)
            angle_y = delta[0] * 3.5  # Adjust sensitivity
            angle_x = -delta[1] * 3.5
            
            q_y = Quaternion.from_axis_angle([0, 1, 0], angle_y)
            q_x = Quaternion.from_axis_angle([1, 0, 0], angle_x)
            
            # Accumulate rotation
            self._rotation = q_y.multiply(q_x.multiply(self._rotation))

        self._prev_normal = hand_position.copy()

    def translate(self, pinch_position):
        """
        Update accumulated translation using coordinates from the pinch gesture.
        """
        if self._mesh is None:
            return

        if self._prev_pinch is not None:
            # Scale displacement
            delta = (pinch_position - self._prev_pinch) * self._translation_speed

            # Map coordinates: x -> x, y -> -y (OpenCV Y increases downwards), z -> z
            self._translation[0] += delta[0]
            self._translation[1] -= delta[1]
            self._translation[2] += delta[2] * 0.5

        self._prev_pinch = pinch_position.copy()

    def render(self, frame):
        """
        Project and draw the loaded 3D mesh directly onto the OpenCV BGR frame.

        Applies:
        - Perspective projection
        - Backface culling
        - Flat shading with directional light source
        - Painter's algorithm (depth sorting)
        - Outline wireframe overlays
        """
        if self._mesh is None:
            return frame

        h, w = frame.shape[:2]
        verts = np.copy(self._mesh.vertices) * self._scale
        triangles = self._mesh.triangles
        mesh_color = self._mesh.color

        # Apply accumulated rotation (3x3 matrix multiplication)
        rot_matrix = self._rotation.to_rotation_matrix()
        verts = (rot_matrix @ verts.T).T

        # Apply accumulated translation
        verts += self._translation

        # Position the object in front of the camera (offset Z-axis)
        # Z-depth 0 would crash, so we offset by 3.0 units away from the lens
        z_offset = 3.0
        z_coords = verts[:, 2] + z_offset

        # Prevent negative depth or division by zero
        z_coords = np.clip(z_coords, 0.1, 100.0)

        # Perspective projection equations
        focal_length = 800.0  # Controls focal zoom
        cx, cy = w / 2.0, h / 2.0  # Center project on frame center

        u = (verts[:, 0] / z_coords) * focal_length + cx
        v = (verts[:, 1] / z_coords) * focal_length + cy

        projected_points = np.column_stack([u, v]).astype(np.int32)

        # Flat shading & backface culling loop
        faces_to_render = []
        for tri in triangles:
            # Retrieve triangle vertices in 3D space
            p0 = verts[tri[0]]
            p1 = verts[tri[1]]
            p2 = verts[tri[2]]

            # Normal vector calculation via cross product of edges
            normal = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(normal)
            if norm < 1e-6:
                continue
            normal /= norm

            # Backface culling: camera looks down the +Z vector.
            # If normal points away from camera (normal.z > 0), skip rendering it.
            if normal[2] > 0:
                continue

            # Directional light source pointing from top-right-front
            light_dir = np.array([0.5, -0.5, -1.0])
            light_dir /= np.linalg.norm(light_dir)
            intensity = max(0.15, np.dot(normal, light_dir))

            # Apply intensity to BGR colors
            r, g, b = mesh_color
            color_bgr = (
                int(b * 255 * intensity),
                int(g * 255 * intensity),
                int(r * 255 * intensity)
            )

            # Store face coordinates, average z-depth (for sorting), and color
            avg_z = np.mean(z_coords[tri])
            faces_to_render.append((avg_z, tri, color_bgr))

        # Sort faces by depth (deepest first) to draw overlapping parts correctly
        faces_to_render.sort(key=lambda x: x[0], reverse=True)

        # Render shaded polygons and wireframes
        for _, tri, color in faces_to_render:
            pts = projected_points[tri]
            # Fill the shaded solid face
            cv2.fillPoly(frame, [pts], color)
            # Overlay a thin white wireframe border to give depth outline definition
            cv2.polylines(frame, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)

        return frame

    def clear(self):
        """Reset scene state and unload mesh."""
        self._mesh = None
        self._rotation = Quaternion.identity()
        self._translation = np.zeros(3, dtype=np.float64)
        self._prev_normal = None
        self._prev_pinch = None

    def close(self):
        """Close visualizer resources."""
        self.clear()
