import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "scripts"))

from dataset_adapters import generate_synthetic_manhattan_scene  # noqa: E402
from eval_metrics import (  # noqa: E402
    bootstrap_ci,
    compute_depth_metrics,
    compute_pointcloud_metrics,
    compute_uncertainty_metrics,
    rotation_geodesic_deg,
)
from plot_cairo import LineSeries, save_line_plot  # noqa: E402


class EvalPipelineTests(unittest.TestCase):
    def test_depth_and_pc_and_uncertainty_metrics(self):
        gt = np.array([[2.0, 4.0], [5.0, 10.0]], dtype=np.float64)
        pred = gt * 1.1
        m = compute_depth_metrics(pred, gt)
        self.assertAlmostEqual(m["AbsRel"], 0.1, places=6)
        self.assertAlmostEqual(m["delta1"], 1.0, places=6)
        self.assertAlmostEqual(m["SILog"], 0.0, places=5)

        pts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0]])
        pcm = compute_pointcloud_metrics(pts, pts, tau=0.1)
        self.assertAlmostEqual(pcm["CD_squared"], 0.0, places=6)
        self.assertAlmostEqual(pcm["F@0.1"], 1.0, places=6)

        um = compute_uncertainty_metrics(gt, gt, np.ones_like(gt))
        self.assertAlmostEqual(um["C95"], 1.0, places=6)
        self.assertAlmostEqual(um["E_coverage"], 0.05, places=6)

    def test_synthetic_scene_so3_and_plotting(self):
        sc = generate_synthetic_manhattan_scene("t0", seed=7)
        self.assertAlmostEqual(float(np.linalg.det(sc.R_cv)), 1.0, places=6)
        self.assertAlmostEqual(rotation_geodesic_deg(sc.R_cv, sc.R_cv, resolve_sign_perm=False), 0.0, places=5)
        ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=200, seed=0)
        self.assertAlmostEqual(ci["mean"], 2.5, places=6)
        with tempfile.TemporaryDirectory() as td:
            out = save_line_plot(
                pathlib.Path(td) / "test_plot",
                "Test",
                "x",
                "y",
                [LineSeries("s1", [1, 2, 3], [1.0, 1.5, 2.0])],
            )
            for p in out.values():
                self.assertTrue(pathlib.Path(p).exists())


if __name__ == "__main__":
    unittest.main()
