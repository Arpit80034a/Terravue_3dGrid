"""E1 (VP & Camera Calibration Accuracy), E2 (Noise Robustness), and
R2 (Focal-Length Perturbation Sensitivity) runners using production calibration.
"""

from __future__ import annotations

import csv
import math
import pathlib
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from realtime.metric_calibration import (  # noqa: E402
    auto_extract_manhattan_vps_lsd,
    backproject_points,
    calibrate_from_vps,
    estimate_vanishing_point_svd,
    make_checkerboard_calibration,
)
from dataset_adapters import (  # noqa: E402
    ExternalDatasetStatus,
    generate_synthetic_manhattan_scene,
)
from eval_metrics import (  # noqa: E402
    bootstrap_ci,
    compute_vp_and_calib_metrics,
)
from plot_cairo import LineSeries, save_line_plot  # noqa: E402


def _make_e1_test_cases(seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    cases = []
    configs = [
        # (name, w, h, f, yaw, pitch, roll, is_infinite_case)
        ("finite_320_a", 320, 240, 290.0, 22.0, -14.0, 5.0, False),
        ("finite_640_a", 640, 480, 580.0, -28.0, 12.0, -4.0, False),
        ("finite_640_b", 640, 480, 720.0, 35.0, -18.0, 8.0, False),
        ("finite_1280_a", 1280, 720, 1100.0, -18.0, -10.0, 3.0, False),
        ("finite_1280_b", 1280, 720, 950.0, 30.0, 16.0, -7.0, False),
        ("infinite_horizon_640", 640, 480, 580.0, 0.0, -10.0, 0.0, True),
        ("infinite_zenith_640", 640, 480, 580.0, 20.0, 0.0, 0.0, True),
        ("infinite_ortho_1280", 1280, 720, 1050.0, 0.0, 0.0, 5.0, True),
    ]
    for idx, (name, w, h, f, yaw, pitch, roll, is_inf) in enumerate(configs):
        scene = generate_synthetic_manhattan_scene(
            scene_id=f"e1_{name}",
            width=w,
            height=h,
            fx=f,
            fy=f,
            cx=w * 0.5 + (0.0 if is_inf else float(rng.uniform(-15, 15))),
            cy=h * 0.5 + (0.0 if is_inf else float(rng.uniform(-12, 12))),
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            seed=seed + idx,
        )
        cases.append({"name": name, "scene": scene, "is_infinite": is_inf})
    return cases


def run_e1(out_dir: pathlib.Path, figures_dir: pathlib.Path, seed: int = 20261209) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = _make_e1_test_cases(seed)
    rows: List[Dict[str, Any]] = []

    for c in cases:
        sc = c["scene"]
        h, w = sc.rgb.shape[:2]
        f_gt = float(sc.K[0, 0])
        c_gt = (float(sc.K[0, 2]), float(sc.K[1, 2]))

        # Method A: Oracle / manual line segments -> SVD VP -> orthogonal VP calibration
        t0 = time.perf_counter()
        vps_manual = []
        for ax in range(3):
            segs = sc.segments_gt_by_axis[ax]
            vp = estimate_vanishing_point_svd(segs) if len(segs) >= 2 else np.zeros(3)
            vps_manual.append(vp)
        vps_manual_arr = np.vstack(vps_manual)
        cal_m = calibrate_from_vps(
            vps_manual_arr,
            w,
            h,
            focal_prior=f_gt if c["is_infinite"] else None,
            principal_prior=c_gt if c["is_infinite"] else None,
            camera_id=sc.scene_id,
        )
        dt_m_ms = (time.perf_counter() - t0) * 1000.0
        if cal_m.valid:
            m_metrics = compute_vp_and_calib_metrics(
                cal_m.fx, (cal_m.cx, cal_m.cy), cal_m.R_cv, vps_manual_arr,
                f_gt, c_gt, sc.R_cv, sc.vps_gt, sc.K,
            )
            rows.append({
                "scene_id": sc.scene_id,
                "dataset": "synthetic_manhattan",
                "method": "manual_oracle_lines",
                "is_infinite": c["is_infinite"],
                "success": True,
                "used_prior": cal_m.used_prior,
                "runtime_ms": dt_m_ms,
                "E_orth": cal_m.orthogonality_residual_before_ortho,
                **m_metrics,
                "failure_reason": "",
            })
        else:
            rows.append({
                "scene_id": sc.scene_id,
                "dataset": "synthetic_manhattan",
                "method": "manual_oracle_lines",
                "is_infinite": c["is_infinite"],
                "success": False,
                "used_prior": cal_m.used_prior,
                "runtime_ms": dt_m_ms,
                "E_orth": cal_m.orthogonality_residual_before_ortho,
                "E_f_pct": float("nan"), "E_c_px": float("nan"), "E_R_deg": float("nan"),
                "E_rot": float("nan"), "E_det": float("nan"), "E_angle_deg": float("nan"),
                "E_VP_px": float("nan"),
                "failure_reason": cal_m.status,
            })

        # Method B: Automatic LSD + RANSAC (unsupervised line extraction)
        t1 = time.perf_counter()
        vps_auto, meta = auto_extract_manhattan_vps_lsd(sc.bgr, seed=seed)
        cal_a = None
        if vps_auto is not None:
            cal_a = calibrate_from_vps(
                vps_auto, w, h,
                focal_prior=f_gt if c["is_infinite"] else None,
                principal_prior=c_gt if c["is_infinite"] else None,
                camera_id=sc.scene_id,
            )
        dt_a_ms = (time.perf_counter() - t1) * 1000.0
        if cal_a is not None and cal_a.valid:
            a_metrics = compute_vp_and_calib_metrics(
                cal_a.fx, (cal_a.cx, cal_a.cy), cal_a.R_cv, vps_auto,
                f_gt, c_gt, sc.R_cv, sc.vps_gt, sc.K,
            )
            rows.append({
                "scene_id": sc.scene_id,
                "dataset": "synthetic_manhattan",
                "method": "auto_lsd_ransac",
                "is_infinite": c["is_infinite"],
                "success": True,
                "used_prior": cal_a.used_prior,
                "runtime_ms": dt_a_ms,
                "E_orth": cal_a.orthogonality_residual_before_ortho,
                **a_metrics,
                "failure_reason": "",
            })
        else:
            rows.append({
                "scene_id": sc.scene_id,
                "dataset": "synthetic_manhattan",
                "method": "auto_lsd_ransac",
                "is_infinite": c["is_infinite"],
                "success": False,
                "used_prior": False,
                "runtime_ms": dt_a_ms,
                "E_orth": float("nan") if cal_a is None else cal_a.orthogonality_residual_before_ortho,
                "E_f_pct": float("nan"), "E_c_px": float("nan"), "E_R_deg": float("nan"),
                "E_rot": float("nan"), "E_det": float("nan"), "E_angle_deg": float("nan"),
                "E_VP_px": float("nan"),
                "failure_reason": meta.get("reason", "") if cal_a is None else cal_a.status,
            })

    csv_path = out_dir / "e1_synthetic_per_scene.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_by_method = {}
    for method in ("manual_oracle_lines", "auto_lsd_ransac"):
        mrows = [r for r in rows if r["method"] == method]
        srows = [r for r in mrows if r["success"]]
        summary_by_method[method] = {
            "n_total": len(mrows),
            "n_success": len(srows),
            "failure_rate": 1.0 - (len(srows) / max(1, len(mrows))),
            "E_f_pct": bootstrap_ci([r["E_f_pct"] for r in srows], seed=seed),
            "E_c_px": bootstrap_ci([r["E_c_px"] for r in srows], seed=seed),
            "E_R_deg": bootstrap_ci([r["E_R_deg"] for r in srows], seed=seed),
            "E_angle_deg": bootstrap_ci([r["E_angle_deg"] for r in srows], seed=seed),
            "runtime_ms": bootstrap_ci([r["runtime_ms"] for r in mrows], seed=seed),
        }

    york_ok, york_msg = ExternalDatasetStatus.check("york_urban")
    nyuvp_ok, nyuvp_msg = ExternalDatasetStatus.check("nyu_vp")
    return {
        "experiment": "E1",
        "synthetic_summary": summary_by_method,
        "external_datasets": {
            "york_urban": {"available": york_ok, "detail": york_msg},
            "nyu_vp": {"available": nyuvp_ok, "detail": nyuvp_msg},
            "note": "GeoCalib / Perspective Fields / Upright require external packages/checkpoints not in offline venv.",
        },
        "csv": str(csv_path),
    }


def run_e2(
    out_dir: pathlib.Path,
    figures_dir: pathlib.Path,
    sigmas: List[float],
    trials: int = 100,
    seed: int = 20261209,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 3 regimes: well-conditioned finite, near-degenerate oblique, infinite-VP + prior
    regimes = [
        ("well_conditioned", 640, 480, 580.0, 24.0, -14.0, 5.0, False),
        ("near_degenerate", 640, 480, 580.0, 5.0, -4.0, 1.5, False),
        ("infinite_vp_prior", 640, 480, 580.0, 0.0, -10.0, 0.0, True),
    ]

    summary_rows = []
    for reg_name, w, h, f_gt, yaw, pitch, roll, is_inf in regimes:
        sc = generate_synthetic_manhattan_scene(
            f"e2_{reg_name}", w, h, f_gt, f_gt, w * 0.5, h * 0.5, yaw, pitch, roll, seed=seed
        )
        c_gt = (w * 0.5, h * 0.5)
        for sigma in sigmas:
            ef_list, ec_list, er_list, eang_list = [], [], [], []
            n_fail = 0
            for _ in range(trials):
                vps = []
                for ax in range(3):
                    noisy_segs = []
                    for seg in sc.segments_gt_by_axis[ax]:
                        p1 = np.array(seg[0]) + rng.normal(0.0, sigma, size=2)
                        p2 = np.array(seg[1]) + rng.normal(0.0, sigma, size=2)
                        noisy_segs.append([p1.tolist(), p2.tolist()])
                    vps.append(estimate_vanishing_point_svd(noisy_segs))
                vps_arr = np.vstack(vps)
                cal = calibrate_from_vps(
                    vps_arr, w, h,
                    focal_prior=f_gt if is_inf else None,
                    principal_prior=c_gt if is_inf else None,
                    camera_id=reg_name,
                )
                if not cal.valid:
                    n_fail += 1
                    continue
                m = compute_vp_and_calib_metrics(
                    cal.fx, (cal.cx, cal.cy), cal.R_cv, vps_arr,
                    f_gt, c_gt, sc.R_cv, sc.vps_gt, sc.K,
                )
                ef_list.append(m["E_f_pct"])
                ec_list.append(m["E_c_px"])
                er_list.append(m["E_R_deg"])
                eang_list.append(m["E_angle_deg"])

            summary_rows.append({
                "regime": reg_name,
                "sigma_px": float(sigma),
                "trials": trials,
                "n_valid": trials - n_fail,
                "rejection_rate": n_fail / float(trials),
                "E_f_pct_mean": float(np.mean(ef_list)) if ef_list else float("nan"),
                "E_f_pct_std": float(np.std(ef_list)) if ef_list else float("nan"),
                "E_c_px_mean": float(np.mean(ec_list)) if ec_list else float("nan"),
                "E_R_deg_mean": float(np.mean(er_list)) if er_list else float("nan"),
                "E_R_deg_std": float(np.std(er_list)) if er_list else float("nan"),
                "E_angle_deg_mean": float(np.mean(eang_list)) if eang_list else float("nan"),
            })

    csv_path = out_dir / "e2_noise_robustness.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plots: E_R vs sigma and rejection rate vs sigma
    er_series = []
    rej_series = []
    for reg_name, *_ in regimes:
        rrows = [r for r in summary_rows if r["regime"] == reg_name]
        xs = [r["sigma_px"] for r in rrows]
        ys = [r["E_R_deg_mean"] for r in rrows]
        stds = [r["E_R_deg_std"] for r in rrows]
        er_series.append(LineSeries(
            label=reg_name,
            x=xs,
            y=ys,
            y_low=[max(0.0, y - s) if math.isfinite(y) and math.isfinite(s) else float("nan") for y, s in zip(ys, stds)],
            y_high=[y + s if math.isfinite(y) and math.isfinite(s) else float("nan") for y, s in zip(ys, stds)],
        ))
        rej_series.append(LineSeries(
            label=reg_name,
            x=xs,
            y=[r["rejection_rate"] * 100.0 for r in rrows],
        ))

    fig_er = save_line_plot(
        figures_dir / "e2_rotation_error_vs_noise",
        "E2: Calibration Rotation Error vs. Line Noise",
        "Endpoint Gaussian noise sigma (px)",
        "Rotation geodesic error E_R (deg)",
        er_series,
    )
    fig_rej = save_line_plot(
        figures_dir / "e2_rejection_rate_vs_noise",
        "E2: Calibration Rejection Rate vs. Line Noise",
        "Endpoint Gaussian noise sigma (px)",
        "Degenerate / invalid rejection rate (%)",
        rej_series,
    )
    return {"experiment": "E2", "csv": str(csv_path), "figures": [fig_er, fig_rej], "rows": summary_rows}


def run_r2(
    out_dir: pathlib.Path,
    figures_dir: pathlib.Path,
    perturb_pcts: List[float],
    seed: int = 20261209,
) -> Dict[str, Any]:
    """R2: Focal-length sensitivity (+/- 10, 20, 30%) keeping depth & all else fixed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = generate_synthetic_manhattan_scene(
        "r2_room", 320, 240, 280.0, 280.0, 160.0, 120.0, 12.0, 10.0, 8.0, seed=seed
    )
    rows = []
    H, W = sc.depth_m.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    g_mask = sc.ground_mask
    w_mask = sc.seg_mask == 1  # side walls (orthogonal to floor)

    for pct in perturb_pcts:
        f_pert = float(sc.K[0, 0]) * (1.0 + pct / 100.0)
        cal_pert = make_checkerboard_calibration(
            f_pert, f_pert, float(sc.K[0, 2]), float(sc.K[1, 2]), W, H, "r2_pert"
        )
        pts_cv = backproject_points(uu, vv, sc.depth_m, cal_pert, to_opengl=False)
        floor_pts = pts_cv[g_mask]
        # Fit plane to back-projected floor points -> measure planarity residual
        centroid = np.mean(floor_pts, axis=0)
        _, _, vt = np.linalg.svd(floor_pts - centroid, full_matrices=False)
        n_fit = vt[-1]
        plane_res_m = float(np.mean(np.abs((floor_pts - centroid) @ n_fit)))

        # Fit wall plane (right wall X > 0) and measure wall-floor angle (true = 90 deg)
        right_wall = pts_cv[w_mask & (uu > W * 0.5)]
        c_w = np.mean(right_wall, axis=0)
        _, _, vt_w = np.linalg.svd(right_wall - c_w, full_matrices=False)
        n_wall = vt_w[-1]
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(np.dot(n_fit, n_wall)))))))
        # Note: angle between normals of perpendicular planes is 90 deg -> error = |90 - angle|
        wall_floor_angle_err = abs(90.0 - angle_deg)

        # Horizontal width distortion on back wall at Z = room_depth (leftmost to rightmost pixel)
        p_left = pts_cv[H // 2, 10]
        p_right = pts_cv[H // 2, W - 10]
        dist_m = float(np.linalg.norm(p_right - p_left))
        rows.append({
            "focal_perturb_pct": pct,
            "focal_px": f_pert,
            "floor_plane_residual_m": plane_res_m,
            "wall_floor_angle_deg": angle_deg,
            "wall_floor_angle_err_deg": wall_floor_angle_err,
            "horizontal_span_m": dist_m,
        })

    # Relative length error vs 0% baseline
    base_span = next(r["horizontal_span_m"] for r in rows if abs(r["focal_perturb_pct"]) < 1e-6)
    for r in rows:
        r["horizontal_length_err_pct"] = abs(r["horizontal_span_m"] - base_span) / base_span * 100.0

    csv_path = out_dir / "r2_focal_sensitivity.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = save_line_plot(
        figures_dir / "r2_focal_sensitivity",
        "R2: Reconstruction Distortion vs. Focal Length Perturbation",
        "Focal length perturbation (%)",
        "Relative horizontal length error (%)",
        [
            LineSeries("Horizontal length err (%)", [r["focal_perturb_pct"] for r in rows], [r["horizontal_length_err_pct"] for r in rows]),
            LineSeries("Wall-floor angle err (deg)", [r["focal_perturb_pct"] for r in rows], [r["wall_floor_angle_err_deg"] for r in rows]),
        ],
    )
    return {"experiment": "R2", "csv": str(csv_path), "figure": fig, "rows": rows}
