import csv
import pathlib
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "scripts"))

from eval_model_manifest import (  # noqa: E402
    depth_metrics,
    fit_inverse_depth,
    load_depth,
    load_manifest,
)


class ExternalModelEvalTests(unittest.TestCase):
    def test_inverse_depth_fit_and_metric_outputs(self):
        truth = np.array([2.0, 4.0, 8.0])
        raw = (1.0 / truth - 0.1) / 0.2
        scale, shift = fit_inverse_depth(raw, truth)
        self.assertAlmostEqual(scale, 0.2, places=6)
        self.assertAlmostEqual(shift, 0.1, places=6)
        predicted = 1.0 / (scale * raw + shift)
        metrics = depth_metrics(predicted, truth)
        self.assertAlmostEqual(metrics["rmse_m"], 0.0, places=7)
        self.assertAlmostEqual(metrics["abs_rel"], 0.0, places=7)
        with self.assertRaises(ValueError):
            fit_inverse_depth(np.array([1.0, 1.0]), np.array([2.0, 3.0]))

    def test_manifest_resolves_paths_and_depth_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            image = root / "frame.png"
            depth = root / "depth.png"
            image.write_bytes(b"fixture")
            cv2.imwrite(str(depth), np.array([[1000, 2500]], dtype=np.uint16))
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("scene_id", "image_path", "depth_path", "depth_scale", "split"),
                )
                writer.writeheader()
                writer.writerow({
                    "scene_id": "scene-1",
                    "image_path": "frame.png",
                    "depth_path": "depth.png",
                    "depth_scale": "1000",
                    "split": "test",
                })
            rows = load_manifest(manifest, root, "test")
            self.assertEqual(len(rows), 1)
            self.assertEqual(pathlib.Path(rows[0]["image_path"]), image)
            self.assertTrue(np.array_equal(
                load_depth(rows[0]["depth_path"], float(rows[0]["depth_scale"])),
                np.array([[1.0, 2.5]], dtype=np.float32),
            ))


if __name__ == "__main__":
    unittest.main()
