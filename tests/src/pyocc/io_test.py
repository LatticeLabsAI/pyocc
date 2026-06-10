"""
Tests for the io module: STEP / STL / BREP save and load round-trips.

These guard against regressions such as the loaders silently returning None
(load_stl/load_brep previously called a non-existent Shape.create_from_topods).
"""

import os
import tempfile
import unittest

from pyocc.io import load_brep, load_step, load_stl, save_brep, save_step, save_stl
from pyocc.solid import Solid


class IOTest(unittest.TestCase):
    """Round-trip tests for the supported file formats."""

    def setUp(self):
        self.box = Solid.make_box(10.0, 20.0, 30.0)
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = self._tmpdir.name

    def tearDown(self):
        self._tmpdir.cleanup()

    def _path(self, name):
        return os.path.join(self.tmp, name)

    def test_step_round_trip(self):
        path = self._path("box.step")
        self.assertTrue(save_step(self.box, path))
        self.assertGreater(os.path.getsize(path), 0)

        loaded = load_step(path)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.num_faces(), 6)

    def test_stl_round_trip(self):
        path = self._path("box.stl")
        self.assertTrue(save_stl(self.box, path, linear_deflection=0.1))
        self.assertGreater(os.path.getsize(path), 0)

        loaded = load_stl(path)
        self.assertIsNotNone(loaded)
        # STL is a triangle mesh, so the box's 6 faces become many triangles.
        self.assertGreater(loaded.num_faces(), 0)

    def test_brep_round_trip(self):
        path = self._path("box.brep")
        self.assertTrue(save_brep(self.box, path))
        self.assertGreater(os.path.getsize(path), 0)

        loaded = load_brep(path)
        self.assertIsNotNone(loaded)
        # BREP is lossless, so the exact 6-face topology survives the round-trip.
        self.assertEqual(loaded.num_faces(), 6)


if __name__ == "__main__":
    unittest.main()
