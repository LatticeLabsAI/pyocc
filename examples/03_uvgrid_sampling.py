"""
Uniform UV-grid sampling of faces and edges.

Run with the `pyocc` conda environment active:

    python examples/03_uvgrid_sampling.py
"""

import numpy as np

from pyocc.solid import Solid
from pyocc.uvgrid import UniformGrid, sample_edge_uniformly, sample_face_uniformly


def main():
    box = Solid.make_box(2.0, 2.0, 2.0)
    face = next(box.faces())
    edge = next(box.edges())

    # --- UniformGrid object over a face ------------------------------------
    grid = UniformGrid(face, u_count=8, v_count=5)
    points = grid.get_points()
    normals = grid.get_normals()
    u_params, v_params = grid.get_parameters()

    print("UniformGrid(face, u_count=8, v_count=5)")
    print(f"  points shape  : {points.shape}   (8 * 5 = 40 samples)")
    print(f"  normals shape : {normals.shape}")
    print(f"  u parameters  : {np.round(u_params, 3)}")
    print(f"  v parameters  : {np.round(v_params, 3)}")
    print(f"  normals unit? : {np.allclose(np.linalg.norm(normals, axis=1), 1.0)}")

    # --- Functional face sampling ------------------------------------------
    face_data = sample_face_uniformly(face, num_u=4, num_v=4)
    print("\nsample_face_uniformly(face, 4, 4)")
    print(f"  keys          : {sorted(face_data)}")
    print(f"  points        : {face_data['points'].shape}")

    # --- Functional edge sampling ------------------------------------------
    edge_data = sample_edge_uniformly(edge, num_points=10)
    print("\nsample_edge_uniformly(edge, 10)")
    print(f"  keys          : {sorted(edge_data)}")
    print(f"  points        : {edge_data['points'].shape}")
    print(f"  tangents unit?: {np.allclose(np.linalg.norm(edge_data['tangents'], axis=1), 1.0)}")
    print(f"  params ascend?: {np.all(np.diff(edge_data['parameters']) >= 0)}")


if __name__ == "__main__":
    main()
