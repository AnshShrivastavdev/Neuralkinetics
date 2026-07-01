"""
Quaternion math — robust 3D rotation without Gimbal lock.

Implements quaternion algebra for composing rotations from hand gestures.
All rotations are accumulated as quaternions and only converted to
rotation matrices when applied to the Open3D mesh.
"""

import numpy as np


class Quaternion:
    """
    Unit quaternion for 3D rotation: q = w + xi + yj + zk

    Stored internally as np.array([w, x, y, z]).
    """

    def __init__(self, components=None):
        """
        Parameters
        ----------
        components : array-like of shape (4,), optional
            [w, x, y, z]. Defaults to identity quaternion [1, 0, 0, 0].
        """
        if components is None:
            self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            self.q = np.array(components, dtype=np.float64)
            self._normalize()

    @property
    def w(self):
        return self.q[0]

    @property
    def x(self):
        return self.q[1]

    @property
    def y(self):
        return self.q[2]

    @property
    def z(self):
        return self.q[3]

    def _normalize(self):
        """Normalize to unit quaternion."""
        norm = np.linalg.norm(self.q)
        if norm > 1e-10:
            self.q /= norm

    @staticmethod
    def identity():
        """Return identity quaternion (no rotation)."""
        return Quaternion([1.0, 0.0, 0.0, 0.0])

    @staticmethod
    def from_axis_angle(axis, angle):
        """
        Create quaternion from rotation axis and angle.

        Parameters
        ----------
        axis : np.ndarray
            Shape (3,) rotation axis (will be normalized).
        angle : float
            Rotation angle in radians.

        Returns
        -------
        Quaternion
        """
        axis = np.asarray(axis, dtype=np.float64)
        norm = np.linalg.norm(axis)
        if norm < 1e-10:
            return Quaternion.identity()

        axis = axis / norm
        half = angle / 2.0
        w = np.cos(half)
        xyz = axis * np.sin(half)
        return Quaternion([w, xyz[0], xyz[1], xyz[2]])

    def multiply(self, other):
        """
        Hamilton product: self * other.

        Parameters
        ----------
        other : Quaternion

        Returns
        -------
        Quaternion
        """
        w1, x1, y1, z1 = self.q
        w2, x2, y2, z2 = other.q

        return Quaternion([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ])

    def conjugate(self):
        """Return conjugate (inverse for unit quaternions)."""
        return Quaternion([self.w, -self.x, -self.y, -self.z])

    def to_rotation_matrix(self):
        """
        Convert to 3×3 rotation matrix.

        Returns
        -------
        np.ndarray
            Shape (3, 3) rotation matrix — no Gimbal lock.
        """
        w, x, y, z = self.q

        return np.array([
            [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
            [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
            [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
        ], dtype=np.float64)

    def to_4x4_matrix(self):
        """
        Convert to 4×4 homogeneous transformation matrix.

        Returns
        -------
        np.ndarray
            Shape (4, 4) matrix with rotation in top-left 3×3 block.
        """
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = self.to_rotation_matrix()
        return mat

    @staticmethod
    def slerp(q1, q2, t):
        """
        Spherical linear interpolation between two quaternions.

        Parameters
        ----------
        q1, q2 : Quaternion
            Start and end orientations.
        t : float
            Interpolation factor in [0, 1].

        Returns
        -------
        Quaternion
        """
        dot = np.dot(q1.q, q2.q)

        # Ensure shortest path
        if dot < 0:
            q2 = Quaternion(-q2.q)
            dot = -dot

        dot = np.clip(dot, -1.0, 1.0)

        # If very close, use linear interpolation
        if dot > 0.9995:
            result = q1.q + t * (q2.q - q1.q)
            return Quaternion(result)

        theta = np.arccos(dot)
        sin_theta = np.sin(theta)

        w1 = np.sin((1 - t) * theta) / sin_theta
        w2 = np.sin(t * theta) / sin_theta

        return Quaternion(w1 * q1.q + w2 * q2.q)

    @staticmethod
    def from_two_vectors(v1, v2):
        """
        Create quaternion that rotates v1 to v2.

        Parameters
        ----------
        v1, v2 : np.ndarray
            Shape (3,) vectors.

        Returns
        -------
        Quaternion
        """
        v1 = np.asarray(v1, dtype=np.float64)
        v2 = np.asarray(v2, dtype=np.float64)

        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-10 or n2 < 1e-10:
            return Quaternion.identity()

        v1 = v1 / n1
        v2 = v2 / n2

        dot = np.dot(v1, v2)

        if dot > 0.9999:
            return Quaternion.identity()

        if dot < -0.9999:
            # 180 degree rotation — find orthogonal axis
            ortho = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(v1, ortho)) > 0.9:
                ortho = np.array([0.0, 1.0, 0.0])
            axis = np.cross(v1, ortho)
            axis = axis / np.linalg.norm(axis)
            return Quaternion([0.0, axis[0], axis[1], axis[2]])

        axis = np.cross(v1, v2)
        w = 1.0 + dot
        return Quaternion([w, axis[0], axis[1], axis[2]])

    def __repr__(self):
        return f"Quaternion(w={self.w:.4f}, x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f})"
