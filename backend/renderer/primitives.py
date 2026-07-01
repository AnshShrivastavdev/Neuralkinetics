"""
3D primitive generation — pre-built custom meshes for recognized shapes.
"""

import numpy as np


class TriangleMesh:
    """Lightweight custom TriangleMesh class substituting Open3D."""

    def __init__(self, other=None):
        if other is not None:
            self.vertices = np.copy(other.vertices)
            self.triangles = np.copy(other.triangles)
            self.color = list(other.color)
        else:
            self.vertices = np.zeros((0, 3), dtype=np.float64)
            self.triangles = np.zeros((0, 3), dtype=np.int32)
            self.color = [0.5, 0.5, 0.9]

    def compute_vertex_normals(self):
        pass

    def paint_uniform_color(self, color):
        self.color = list(color)

    def get_center(self):
        if len(self.vertices) == 0:
            return np.zeros(3)
        return np.mean(self.vertices, axis=0)

    def translate(self, vector):
        self.vertices += np.asarray(vector, dtype=np.float64)


def create_cube(size=1.0):
    """Create a cube mesh centered at origin."""
    s = size / 2.0
    vertices = np.array([
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]
    ], dtype=np.float64)

    # 12 triangles
    triangles = np.array([
        [0, 2, 1], [0, 3, 2],  # Front
        [1, 6, 5], [1, 2, 6],  # Right
        [5, 7, 4], [5, 6, 7],  # Back
        [4, 3, 0], [4, 7, 3],  # Left
        [3, 6, 2], [3, 7, 6],  # Top
        [0, 1, 5], [0, 5, 4]   # Bottom
    ], dtype=np.int32)

    mesh = TriangleMesh()
    mesh.vertices = vertices
    mesh.triangles = triangles
    mesh.paint_uniform_color([0.35, 0.75, 0.95])
    return mesh


def create_sphere(radius=0.5, resolution=20):
    """Create a sphere mesh centered at origin."""
    vertices = []
    for i in range(resolution + 1):
        lat = -np.pi / 2 + i * np.pi / resolution
        cos_lat = np.cos(lat)
        sin_lat = np.sin(lat)
        for j in range(resolution):
            lon = j * 2 * np.pi / resolution
            cos_lon = np.cos(lon)
            sin_lon = np.sin(lon)
            x = radius * cos_lat * cos_lon
            y = radius * sin_lat
            z = radius * cos_lat * sin_lon
            vertices.append([x, y, z])

    vertices = np.array(vertices, dtype=np.float64)
    triangles = []

    for i in range(resolution):
        for j in range(resolution):
            p0 = i * resolution + j
            p1 = i * resolution + (j + 1) % resolution
            p2 = (i + 1) * resolution + j
            p3 = (i + 1) * resolution + (j + 1) % resolution

            triangles.append([p0, p1, p3])
            triangles.append([p0, p3, p2])

    triangles = np.array(triangles, dtype=np.int32)
    mesh = TriangleMesh()
    mesh.vertices = vertices
    mesh.triangles = triangles
    mesh.paint_uniform_color([0.35, 0.75, 0.95])
    return mesh


def create_pyramid(base_size=1.0, height=1.2):
    """Create a triangular pyramid (tetrahedron-like) mesh."""
    h_tri = base_size * np.sqrt(3) / 2
    vertices = np.array([
        [0, 0, -h_tri / 3],                 # Base vertex 0
        [-base_size / 2, 0, h_tri * 2 / 3],   # Base vertex 1
        [base_size / 2, 0, h_tri * 2 / 3],    # Base vertex 2
        [0, height, 0],                       # Apex
    ], dtype=np.float64)

    # Center at origin
    vertices -= vertices.mean(axis=0)

    triangles = np.array([
        [0, 2, 1],  # Base
        [0, 1, 3],  # Side 1
        [1, 2, 3],  # Side 2
        [2, 0, 3],  # Side 3
    ], dtype=np.int32)

    mesh = TriangleMesh()
    mesh.vertices = vertices
    mesh.triangles = triangles
    mesh.paint_uniform_color([0.35, 0.75, 0.95])
    return mesh


def create_cylinder(radius=0.5, height=1.0, resolution=20):
    """Create a cylinder mesh centered at origin."""
    vertices = []
    h = height / 2.0
    for i in range(resolution):
        theta = i * 2 * np.pi / resolution
        x = radius * np.cos(theta)
        z = radius * np.sin(theta)
        vertices.append([x, -h, z])
        vertices.append([x, h, z])

    top_center_idx = len(vertices)
    vertices.append([0.0, -h, 0.0])
    bottom_center_idx = len(vertices)
    vertices.append([0.0, h, 0.0])

    vertices = np.array(vertices, dtype=np.float64)
    triangles = []

    # Side faces
    for i in range(resolution):
        j = (i + 1) % resolution
        t0 = 2 * i
        b0 = 2 * i + 1
        t1 = 2 * j
        b1 = 2 * j + 1

        triangles.append([t0, b0, b1])
        triangles.append([t0, b1, b1])  # Note: fix formatting in translation to sides

    # Correct triangulation of side quads
    triangles = []
    for i in range(resolution):
        j = (i + 1) % resolution
        t0 = 2 * i
        b0 = 2 * i + 1
        t1 = 2 * j
        b1 = 2 * j + 1
        triangles.append([t0, b0, b1])
        triangles.append([t0, b1, t1])

    # Top/bottom caps
    for i in range(resolution):
        j = (i + 1) % resolution
        t0 = 2 * i
        t1 = 2 * j
        b0 = 2 * i + 1
        b1 = 2 * j + 1
        triangles.append([top_center_idx, t1, t0])
        triangles.append([bottom_center_idx, b0, b1])

    triangles = np.array(triangles, dtype=np.int32)
    mesh = TriangleMesh()
    mesh.vertices = vertices
    mesh.triangles = triangles
    mesh.paint_uniform_color([0.35, 0.75, 0.95])
    return mesh
