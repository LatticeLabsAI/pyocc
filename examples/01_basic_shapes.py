"""
Basic shape creation, geometric properties, and Boolean operations.

Run with the `pyocc` conda environment active:

    python examples/01_basic_shapes.py
"""

import numpy as np

from pyocc.solid import Solid


def main():
    # --- Create primitive solids -------------------------------------------
    box = Solid.make_box(10, 20, 30)
    sphere = Solid.make_sphere(radius=15, center=np.array([25, 0, 0]))
    cylinder = Solid.make_cylinder(radius=5, height=40)

    for name, solid in [("box", box), ("sphere", sphere), ("cylinder", cylinder)]:
        print(f"{name:9s} volume={solid.volume():10.2f}  area={solid.area():10.2f}")

    # --- Geometric properties ----------------------------------------------
    bbox = box.box()
    print("\nbox center of mass :", np.round(box.center_of_mass(), 3))
    print("box bounding min   :", np.round(bbox.min, 3))
    print("box bounding max   :", np.round(bbox.max, 3))
    print("box is valid       :", box.valid())
    print("box faces/edges/verts:", box.num_faces(), box.num_edges(), box.num_vertices())

    # --- Boolean operations ------------------------------------------------
    overlap_box = Solid.make_box(10, 10, 10)
    overlap_sphere = Solid.make_sphere(radius=6, center=np.array([10, 5, 5]))

    union = Solid.union(overlap_box, overlap_sphere)
    difference = Solid.difference(overlap_box, overlap_sphere)
    intersection = Solid.intersection(overlap_box, overlap_sphere)

    print("\nBoolean results (volume):")
    print(f"  union        : {union.volume():.2f}")
    print(f"  difference   : {difference.volume():.2f}")
    print(f"  intersection : {intersection.volume():.2f}")

    # --- Transformations ---------------------------------------------------
    moved = box.translate(np.array([100, 0, 0]))
    scaled = box.scale(2.0)
    rotated = box.rotate_axis_angle(axis=(0, 0, 1), angle=np.pi / 4)
    print("\ntranslated center  :", np.round(moved.center_of_mass(), 3))
    print("scaled volume      :", round(scaled.volume(), 2), "(8x original)")
    print("rotated is valid   :", rotated.valid())


if __name__ == "__main__":
    main()
