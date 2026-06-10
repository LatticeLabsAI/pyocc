"""
File I/O: write and read STEP, STL, and native BREP formats.

Run with the `pyocc` conda environment active:

    python examples/04_file_io.py
"""

import tempfile
from pathlib import Path

from pyocc.io import load_brep, load_step, load_stl, save_brep, save_step, save_stl
from pyocc.solid import Solid


def main():
    box = Solid.make_box(10, 20, 30)

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        # STEP -- industry-standard CAD exchange (exact B-rep) --------------
        step_path = tmp / "box.step"
        save_step(box, step_path)
        step_shape = load_step(step_path)
        print(
            f"STEP -> {step_path.name:9s} {step_path.stat().st_size:6d} bytes  "
            f"reloaded faces={step_shape.num_faces()}"
        )

        # STL -- triangle mesh for 3D printing (tessellated) ----------------
        stl_path = tmp / "box.stl"
        save_stl(box, stl_path, linear_deflection=0.1)
        stl_shape = load_stl(stl_path)
        print(
            f"STL  -> {stl_path.name:9s} {stl_path.stat().st_size:6d} bytes  "
            f"reloaded faces={stl_shape.num_faces()} (mesh triangles)"
        )

        # BREP -- native OpenCASCADE binary (fastest, lossless) -------------
        brep_path = tmp / "box.brep"
        save_brep(box, brep_path)
        brep_shape = load_brep(brep_path)
        print(
            f"BREP -> {brep_path.name:9s} {brep_path.stat().st_size:6d} bytes  "
            f"reloaded faces={brep_shape.num_faces()}"
        )


if __name__ == "__main__":
    main()
