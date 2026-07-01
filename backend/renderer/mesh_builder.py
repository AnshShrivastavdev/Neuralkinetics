"""
Mesh builder — converts 2D polygons into 3D meshes using the custom TriangleMesh class.
"""

import numpy as np
from scipy.spatial import Delaunay

from .primitives import TriangleMesh, create_cube, create_sphere, create_pyramid


class MeshBuilder:
    """Builds 3D meshes from classified 2D shapes."""

    def __init__(self, extrusion_depth=0.4):
        """
        Parameters
        ----------
        extrusion_depth : float
            Depth for freeform polygon extrusion.
        """
        self.depth = extrusion_depth

    def build(self, vertices_2d, shape_name):
        """
        Build a 3D mesh from a classified 2D polygon.

        Parameters
        ----------
        vertices_2d : np.ndarray
            Shape (N, 2) polygon vertices in pixel coordinates.
        shape_name : str
            Output of ShapeClassifier: "triangle", "square", "circle", "freeform"

        Returns
        -------
        TriangleMesh
        """
        if shape_name == "square":
            return create_cube(size=0.7)

        if shape_name == "circle":
            return create_sphere(radius=0.35)

        if shape_name == "triangle":
            return create_pyramid(base_size=0.7, height=0.85)

        # Freeform — extrude the raw polygon
        return self._extrude_polygon(vertices_2d)

    def _extrude_polygon(self, vertices_2d):
        """
        Extrude a 2D polygon into a 3D mesh along the Z-axis.
        """
        pts = np.array(vertices_2d, dtype=np.float64)
        n = len(pts)

        if n < 3:
            # Not enough points — return a small sphere as fallback
            return create_sphere(radius=0.2)

        # Normalize and scale down to 0.7 of bounding box centered at origin
        centroid = pts.mean(axis=0)
        pts -= centroid
        max_extent = np.max(np.abs(pts))
        if max_extent > 1e-6:
            pts = (pts / max_extent) * 0.7

        # Front face vertices (z = -depth/2)
        scaled_depth = self.depth * 0.7
        front_z = -scaled_depth / 2
        front_verts = np.column_stack([pts, np.full(n, front_z)])

        # Back face vertices (z = +depth/2)
        back_z = scaled_depth / 2
        back_verts = np.column_stack([pts, np.full(n, back_z)])

        # All vertices: [front_0..front_n, back_0..back_n]
        all_verts = np.vstack([front_verts, back_verts])

        # Triangulate front face
        try:
            tri = Delaunay(pts)
            front_tris = tri.simplices  # indices into front vertices
        except Exception:
            # Fallback: fan triangulation from centroid
            front_tris = []
            for i in range(n):
                front_tris.append([0, i, (i + 1) % n])
            front_tris = np.array(front_tris)

        # Back face triangles (same but shifted by n, reversed winding)
        back_tris = front_tris[:, ::-1] + n

        # Side faces — connect front edge to back edge
        side_tris = []
        for i in range(n):
            j = (i + 1) % n
            fi, fj = i, j
            bi, bj = i + n, j + n

            # Two triangles per quad
            side_tris.append([fi, fj, bj])
            side_tris.append([fi, bj, bi])

        side_tris = np.array(side_tris, dtype=np.int32)

        # Combine all triangles
        all_tris = np.vstack([front_tris, back_tris, side_tris])

        # Build custom mesh
        mesh = TriangleMesh()
        mesh.vertices = all_verts
        mesh.triangles = all_tris
        mesh.paint_uniform_color([0.35, 0.75, 0.95])

        return mesh
