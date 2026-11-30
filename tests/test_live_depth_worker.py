import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from realtime.depth_worker import depth_to_proximity


class RelativeDepthTests(unittest.TestCase):
    def test_normalizes_and_inverts_relative_depth(self):
        depth = np.arange(100, dtype=np.float32).reshape(10, 10)
        proximity = depth_to_proximity(depth)
        inverted = depth_to_proximity(depth, invert=True)
        self.assertEqual(int(proximity[0, 0]), 0)
        self.assertEqual(int(proximity[-1, -1]), 255)
        self.assertEqual(int(inverted[0, 0]), 255)
        self.assertEqual(int(inverted[-1, -1]), 0)

    def test_constant_and_nonfinite_depth_stays_finite(self):
        proximity = depth_to_proximity(np.full((4, 4), np.nan))
        self.assertTrue(np.all(proximity == 127))
        constant = depth_to_proximity(np.ones((4, 4), dtype=np.float32))
        self.assertTrue(np.all(constant == 127))


if __name__ == "__main__":
    unittest.main()
