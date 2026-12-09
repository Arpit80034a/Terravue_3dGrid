import pathlib
import socket
import struct
import subprocess
import sys
import time
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from realtime.metric_calibration import (  # noqa: E402
    DepthDisplayNormalizer,
    backproject_points,
    calibrate_from_vps,
    can_apply_calibration,
    compute_depth_proxy,
    estimate_vanishing_point_svd,
    evaluate_depth_fit,
    fit_affine,
    fit_ground_plane_assisted,
    fit_inverse_depth,
    fit_scale_only,
    intersect_ground_plane,
    make_checkerboard_calibration,
    project_points_cv,
    propagate_depth_and_3d_uncertainty,
    rescale_calibration,
    semantic_regularize_depth,
)
from realtime.depth_worker import resolve_device, resolve_model_config  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class M1ToM4Tests(unittest.TestCase):
    def test_zoedepth_is_explicitly_tagged_as_metric(self):
        model_id, is_metric = resolve_model_config("zoedepth")
        self.assertEqual(model_id, "Intel/zoedepth-nyu-kitti")
        self.assertTrue(is_metric)
        relative_id, is_metric = resolve_model_config("depth_anything")
        self.assertEqual(relative_id, "depth-anything/Depth-Anything-V2-Small-hf")
        self.assertFalse(is_metric)
        with self.assertRaises(ValueError):
            resolve_model_config("unknown")
        self.assertEqual(str(resolve_device("cpu")), "cpu")
        with self.assertRaises(ValueError):
            resolve_device("other")

    def test_m1_fits_and_failure_modes(self):
        z = np.array([1.5, 2.5, 4.0, 8.0], dtype=np.float64)
        a_true, b_true = 0.25, 0.04
        r = (1.0 / z - b_true) / a_true

        fit_inv = fit_inverse_depth(r, z)
        self.assertTrue(fit_inv.valid)
        self.assertAlmostEqual(fit_inv.scale, a_true, places=6)
        self.assertAlmostEqual(fit_inv.shift, b_true, places=6)
        pred_z, ok = evaluate_depth_fit(r, fit_inv)
        self.assertTrue(np.all(ok))
        self.assertTrue(np.allclose(pred_z, z, atol=1e-5))

        # Direct proxy affine recovery
        r_dir = (z - 0.3) / 1.8
        fit_aff = fit_affine(r_dir, z, polarity="direct_depth")
        self.assertTrue(fit_aff.valid)
        self.assertAlmostEqual(fit_aff.scale, 1.8, places=6)
        self.assertAlmostEqual(fit_aff.shift, 0.3, places=6)

        # Scale-only recovery
        fit_sc = fit_scale_only(2.0 * z, z, polarity="direct_depth")
        self.assertTrue(fit_sc.valid)
        self.assertAlmostEqual(fit_sc.scale, 0.5, places=6)

        # Failure rejections: empty, constant, nonfinite, negative
        self.assertFalse(fit_inverse_depth([], []).valid)
        self.assertFalse(fit_inverse_depth([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]).valid)
        self.assertFalse(fit_scale_only([0.0, -1.0], [2.0, 3.0], polarity="inverse_depth").valid)
        self.assertFalse(fit_affine([1.0, 2.0], [-1.0, 2.0]).valid)

        # Invalid zero-disparity mask on proxy
        proxy, mask = compute_depth_proxy(np.array([0.0, -0.5, 2.0, np.nan]), polarity="inverse_depth")
        self.assertListEqual(mask.tolist(), [False, False, True, False])
        self.assertAlmostEqual(proxy[2], 0.5, places=6)

    def test_m2_shared_calibration_and_vp_parity(self):
        f_true = 850.0
        cx_true, cy_true = 640.0, 360.0
        x = np.array([0.8, 0.0, 0.6])
        y = np.array([0.36, 0.8, -0.48])
        z = np.cross(x, y)
        z = z / np.linalg.norm(z)

        def proj(d):
            return [f_true * d[0] + cx_true * d[2], f_true * d[1] + cy_true * d[2], d[2]]

        cal = calibrate_from_vps([proj(x), proj(y), proj(z)], 1280, 720, camera_id="cam_a")
        self.assertTrue(cal.valid)
        self.assertFalse(cal.metric_scale_valid)
        self.assertAlmostEqual(cal.fx, f_true, places=2)
        self.assertAlmostEqual(cal.cx, cx_true, places=2)
        self.assertAlmostEqual(cal.cy, cy_true, places=2)
        self.assertLess(cal.rotation_ortho_error_frob, 1e-6)
        self.assertLess(cal.rotation_det_error, 1e-6)

        # Rescaling + crop
        rescaled = rescale_calibration(cal, 640, 480, crop_x=160, crop_y=0, crop_width=960, crop_height=720)
        self.assertAlmostEqual(rescaled.fx, f_true * (640.0 / 960.0), places=2)
        self.assertAlmostEqual(rescaled.cx, (cx_true - 160.0) * (640.0 / 960.0), places=2)

        # Guard against unrelated camera
        ok_other, _ = can_apply_calibration(cal, "cam_b", 1280, 720)
        self.assertFalse(ok_other)
        ok_same, _ = can_apply_calibration(cal, "cam_a", 640, 480)
        self.assertTrue(ok_same)

        # Projection/backprojection roundtrip
        p_cv = backproject_points(np.array([150.0]), np.array([220.0]), np.array([4.2]), cal, to_opengl=False)
        uv = project_points_cv(p_cv, cal)
        self.assertAlmostEqual(float(uv[0, 0]), 150.0, places=3)
        self.assertAlmostEqual(float(uv[0, 1]), 220.0, places=3)

        # SVD VP estimation
        segs = [[[0.0, 20.0], [120.0, 80.0]], [[10.0, 100.0], [120.0, 80.0]], [[20.0, 30.0], [120.0, 80.0]]]
        vp = estimate_vanishing_point_svd(segs)
        self.assertAlmostEqual(float(vp[0]), 120.0, places=2)
        self.assertAlmostEqual(float(vp[1]), 80.0, places=2)

    def test_m3_normalizer_modes_and_reset(self):
        norm = DepthDisplayNormalizer(mode="fixed_reference", fixed_low=0.0, fixed_high=4.0)
        f1 = np.array([[0.1, 1.0], [2.0, 4.0]], dtype=np.float32)
        f2 = np.array([[0.2, 1.0], [2.0, 3.0]], dtype=np.float32)
        u1, _, _ = norm.to_uint8(f1)
        u2, _, _ = norm.to_uint8(f2)
        self.assertEqual(int(u1[0, 1]), int(u2[0, 1]))

        sm = DepthDisplayNormalizer(mode="smoothed", ema_alpha=0.5)
        _ = sm.smooth_raw(f1)
        s2 = sm.smooth_raw(f2)
        self.assertAlmostEqual(float(s2[1, 1]), 3.5, places=4)
        sm.reset()
        s_reset = sm.smooth_raw(f2)
        self.assertAlmostEqual(float(s_reset[1, 1]), 3.0, places=4)

    def test_m4_ground_plane_uncertainty_and_semantic_reg(self):
        cal = make_checkerboard_calibration(600.0, 600.0, 320.0, 240.0, 640, 480, "cam0")
        normal = np.array([0.0, 1.0, 0.0])
        d0 = -1.5
        z_ray, ok_ray = intersect_ground_plane(
            np.array([320.0, 320.0]), np.array([240.0, 440.0]), cal, normal, d0
        )
        self.assertFalse(bool(ok_ray[0]))  # horizon ray excluded
        self.assertTrue(bool(ok_ray[1]))
        self.assertAlmostEqual(float(z_ray[1]), 4.5, places=4)

        # Ground-plane assisted fit from 1 physical ref + ground pixels
        a_t, b_t = 0.3, 0.1
        phys_z = np.array([2.0])
        phys_r = (1.0 / phys_z - b_t) / a_t
        g_uv = np.array([[320, 340], [320, 390], [320, 440]], dtype=np.float64)
        g_z, _ = intersect_ground_plane(g_uv[:, 0], g_uv[:, 1], cal, normal, d0)
        g_r = (1.0 / g_z - b_t) / a_t
        fit = fit_ground_plane_assisted(phys_r, phys_z, [1.0], g_uv, g_r, cal, normal, d0)
        self.assertTrue(fit.valid)
        self.assertEqual(fit.physical_ref_count, 1)
        self.assertEqual(fit.ground_ref_count, 3)
        self.assertAlmostEqual(fit.scale, a_t, places=4)
        self.assertAlmostEqual(fit.shift, b_t, places=4)

        # Uncertainty propagation & semantic regularization
        raw_grid = np.full((16, 16), float(phys_r[0]), dtype=np.float32)
        z_m, sig_z, u3d = propagate_depth_and_3d_uncertainty(raw_grid, fit, cal)
        self.assertTrue(np.all(z_m > 0.0) and np.all(sig_z > 0.0) and np.all(u3d > 0.0))

        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        seg = np.zeros((16, 16), dtype=np.int32)
        seg[:, 8:] = 1
        d_noisy = np.ones((16, 16), dtype=np.float64) * 2.0
        d_noisy[:, 8:] = 6.0
        d_reg = semantic_regularize_depth(d_noisy, rgb, seg, beta=8.0, iterations=5)
        self.assertGreater(float(d_reg[:, 8:].mean() - d_reg[:, :8].mean()), 3.9)

    def test_live_tvf2_replay_worker_end_to_end(self):
        port = _find_free_port()
        worker = ROOT / "src" / "realtime" / "depth_worker.py"
        img_path = ROOT / "texture" / "input.jpg"
        proc = subprocess.Popen(
            [
                sys.executable,
                str(worker),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--replay-image",
                str(img_path),
                "--width",
                "160",
                "--height",
                "120",
                "--inference-size",
                "140",
                "--stream-fps",
                "10",
                "--max-frames",
                "3",
                "--timeout-s",
                "20",
                "--wait-first-inference",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            sock = None
            deadline = time.time() + 45.0
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                    break
                except OSError:
                    time.sleep(0.25)
            if sock is None:
                out_s, err_s = proc.communicate(timeout=2) if proc.poll() is not None else ("", "")
                self.fail(f"Failed to connect to depth_worker TVF2 socket: stdout={out_s} stderr={err_s}")
            header_fmt = struct.Struct("<4sIIQddffffI")
            packets = []
            buf = b""
            with sock:
                sock.settimeout(20.0)
                while len(packets) < 3:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                    while len(buf) >= header_fmt.size:
                        magic, w, h, inf_id, cap_ts, inf_ts, inf_ms, fps, rmin, rmax, nmode = header_fmt.unpack_from(buf, 0)
                        self.assertEqual(magic, b"TVF2")
                        npx = w * h
                        total = header_fmt.size + npx * 3 + npx + npx * 4
                        if len(buf) < total:
                            break
                        raw = np.frombuffer(buf, dtype=np.float32, count=npx, offset=header_fmt.size + npx * 4)
                        packets.append((inf_id, cap_ts, inf_ts, raw.copy(), nmode))
                        buf = buf[total:]
            self.assertGreaterEqual(len(packets), 2)
            self.assertGreaterEqual(packets[-1][0], 1)
            self.assertGreater(float(np.max(packets[-1][3])), 0.0)
            self.assertTrue(np.all(np.isfinite(packets[-1][3])))
            self.assertEqual(packets[-1][4] & 0x7FFFFFFF, 2)
            self.assertEqual(packets[-1][4] & 0x80000000, 0)
            self.assertLessEqual(packets[-1][1], packets[-1][2])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
