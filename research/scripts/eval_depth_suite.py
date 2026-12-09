"""Depth, Reference-Efficiency, Geometry-Assisted Calibration, Ablation (A1-A8),
Latency (E9), Temporal Stability (E10), and Additional Validation (R1,R3-R6) runners.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    DepthAnythingForDepthEstimation,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from realtime.metric_calibration import (  # noqa: E402
    CameraCalibration,
    DepthDisplayNormalizer,
    auto_extract_manhattan_vps_lsd,
    backproject_points,
    calibrate_from_vps,
    estimate_vanishing_point_svd,
    evaluate_depth_fit,
    fit_affine,
    fit_ground_plane_assisted,
    fit_inverse_depth,
    fit_scale_only,
    make_checkerboard_calibration,
    make_default_calibration,
    propagate_depth_and_3d_uncertainty,
    semantic_regularize_depth,
)
from dataset_adapters import (  # noqa: E402
    ExternalDatasetStatus,
    SyntheticScene,
    generate_synthetic_manhattan_scene,
    generate_synthetic_suite,
)
from eval_metrics import (  # noqa: E402
    bootstrap_ci,
    compute_depth_metrics,
    compute_pointcloud_metrics,
    compute_uncertainty_metrics,
    paired_significance,
    rotation_geodesic_deg,
)
from plot_cairo import LineSeries, save_line_plot  # noqa: E402


MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
SEG_MODEL_ID = "nvidia/segformer-b2-finetuned-ade-512-512"


class DepthModelRunner:
    def __init__(self, inference_size: int = 224, threads: int = 4) -> None:
        torch.set_num_threads(max(1, min(threads, torch.get_num_threads())))
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=True)
        self.processor.size = {"height": inference_size, "width": inference_size}
        self.model = DepthAnythingForDepthEstimation.from_pretrained(MODEL_ID, local_files_only=True).eval()

    def predict(self, rgb: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        inputs = self.processor(images=rgb, return_tensors="pt")
        with torch.inference_mode():
            pred = self.model(**inputs).predicted_depth
            raw = (
                F.interpolate(pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False)
                .squeeze()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        ms = (time.perf_counter() - t0) * 1000.0
        return raw, ms


def _get_or_compute_cached_raw(
    scenes: List[SyntheticScene],
    cache_dir: pathlib.Path,
    runner: Optional[DepthModelRunner] = None,
) -> Dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_map: Dict[str, np.ndarray] = {}
    for sc in scenes:
        npy_path = cache_dir / f"{sc.scene_id}_dav2_raw.npy"
        if npy_path.exists():
            raw_map[sc.scene_id] = np.load(npy_path)
        else:
            if runner is None:
                runner = DepthModelRunner()
            raw, _ = runner.predict(sc.rgb)
            np.save(npy_path, raw)
            raw_map[sc.scene_id] = raw
    return raw_map


def verify_m1(out_dir: pathlib.Path, cache_dir: pathlib.Path, seed: int = 20261209) -> Dict[str, Any]:
    """Verify raw Depth Anything V2 Small polarity & convention empirically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = DepthModelRunner()
    scenes = generate_synthetic_suite(n_scenes=4, width=320, height=240, seed=seed)
    raw_map = _get_or_compute_cached_raw(scenes, cache_dir, runner)

    corr_inv_z, corr_z = [], []
    zero_fracs = []
    for sc in scenes:
        r = raw_map[sc.scene_id].astype(np.float64)
        z = sc.depth_m
        m = sc.valid_mask & np.isfinite(r)
        corr_inv_z.append(float(np.corrcoef(r[m], 1.0 / z[m])[0, 1]))
        corr_z.append(float(np.corrcoef(r[m], z[m])[0, 1]))
        zero_fracs.append(float(np.mean(r <= 1e-4)))

    # Also test real texture/input.jpg
    real_img = cv2.cvtColor(cv2.resize(cv2.imread(str(ROOT / "texture" / "input.jpg")), (640, 480)), cv2.COLOR_BGR2RGB)
    raw_real, real_ms = runner.predict(real_img)
    res = {
        "model_id": MODEL_ID,
        "synthetic_rooms_tested": len(scenes),
        "pearson_corr_raw_vs_inv_Z_mean": float(np.mean(corr_inv_z)),
        "pearson_corr_raw_vs_Z_mean": float(np.mean(corr_z)),
        "zero_or_clipped_disparity_fraction_synth": float(np.mean(zero_fracs)),
        "real_input_jpg_640x480": {
            "min": float(np.min(raw_real)),
            "max": float(np.max(raw_real)),
            "mean": float(np.mean(raw_real)),
            "p2": float(np.percentile(raw_real, 2.0)),
            "p98": float(np.percentile(raw_real, 98.0)),
            "zero_fraction": float(np.mean(raw_real <= 1e-4)),
            "inference_ms": real_ms,
        },
        "conclusion": "DA-V2 Small outputs non-negative relative inverse depth (disparity-like: positive correlation with 1/Z, negative correlation with Z; sky/far pixels can clip to 0.0).",
    }
    (out_dir / "m1_convention_verification.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_e3_e4_e5_e7(
    out_dir: pathlib.Path,
    figures_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    budgets: List[int],
    trials: int = 20,
    target_rmse_m: float = 0.5,
    heldout_count: int = 400,
    seed: int = 20261209,
) -> Dict[str, Any]:
    """Runs E3, E4, E5, and E7 on the 12 controlled rendered scenes (real DA-V2 Small)
    and checks NYU Depth V2 / KITTI external dataset availability.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = generate_synthetic_suite(n_scenes=12, width=320, height=240, seed=seed)
    raw_map = _get_or_compute_cached_raw(scenes, cache_dir)
    rng = np.random.default_rng(seed)

    # Pre-sample disjoint held-out evaluation mask (400 pixels) and candidate reference pool per scene
    scene_splits = {}
    for sc in scenes:
        valid_coords = np.argwhere(sc.valid_mask)
        perm = rng.permutation(len(valid_coords))
        test_idx = perm[:heldout_count]
        pool_idx = perm[heldout_count:]
        test_mask = np.zeros_like(sc.valid_mask, dtype=bool)
        test_pts = valid_coords[test_idx]
        test_mask[test_pts[:, 0], test_pts[:, 1]] = True

        # Ground pixels strictly in pool (never overlapping held-out test_mask!)
        g_coords = np.argwhere(sc.ground_mask & (~test_mask))
        scene_splits[sc.scene_id] = {
            "test_mask": test_mask,
            "pool_coords": valid_coords[pool_idx],
            "ground_pool_coords": g_coords,
        }

    # --- E3 + E4 + E5 sweep across budgets ---
    per_trial_rows: List[Dict[str, Any]] = []
    methods = [
        "scale_only",
        "affine",
        "inverse_depth",
        "geom_known_plane_invdepth",
        "geom_vp_est_plane_invdepth",
    ]

    for sc in scenes:
        raw = raw_map[sc.scene_id]
        gt = sc.depth_m
        sp = scene_splits[sc.scene_id]
        test_mask = sp["test_mask"]
        pool = sp["pool_coords"]
        g_pool = sp["ground_pool_coords"]
        h, w = gt.shape
        cal_true = make_checkerboard_calibration(
            float(sc.K[0, 0]), float(sc.K[1, 1]), float(sc.K[0, 2]), float(sc.K[1, 2]), w, h, sc.scene_id
        )

        # Estimate VP-based calibration + rotated camera normal for geom_vp_est_plane_invdepth
        vps_manual = np.vstack([estimate_vanishing_point_svd(sc.segments_gt_by_axis[ax]) for ax in range(3)])
        cal_vp = calibrate_from_vps(vps_manual, w, h, camera_id=sc.scene_id)
        # Camera height h_c is disclosed as external supervision; plane normal in CV frame from VP R_cv * [0,1,0]
        if cal_vp.valid:
            # Find the world axis column in R_cv closest to image vertical (+Y_cv)
            cand_normals = [cal_vp.R_cv[:, ax] for ax in range(3)]
            best_n = max(cand_normals, key=lambda v: abs(float(v[1])))
            if best_n[1] < 0:
                best_n = -best_n
            n_vp = best_n
            d0_vp = -sc.camera_height_m
        else:
            n_vp = np.array([0.0, 1.0, 0.0])
            d0_vp = -sc.camera_height_m

        for n_ref in budgets:
            for tr in range(trials):
                chosen = pool[rng.choice(len(pool), size=n_ref, replace=False)]
                ref_r = raw[chosen[:, 0], chosen[:, 1]]
                ref_z = gt[chosen[:, 0], chosen[:, 1]]

                # Ground sample pool (16 ground pixels) for geometry-assisted methods
                if len(g_pool) >= 16:
                    g_sel = g_pool[rng.choice(len(g_pool), size=16, replace=False)]
                else:
                    g_sel = g_pool
                g_uv = np.column_stack([g_sel[:, 1], g_sel[:, 0]]) if len(g_sel) > 0 else np.zeros((0, 2))
                g_r = raw[g_sel[:, 0], g_sel[:, 1]] if len(g_sel) > 0 else np.zeros((0,))

                fits = {
                    "scale_only": fit_scale_only(ref_r, ref_z, polarity="inverse_depth"),
                    "affine": fit_affine(ref_r, ref_z, polarity="inverse_depth"),
                    "inverse_depth": fit_inverse_depth(ref_r, ref_z),
                    "geom_known_plane_invdepth": fit_ground_plane_assisted(
                        ref_r, ref_z, None, g_uv, g_r, cal_true, sc.plane_normal_cv, sc.plane_d0,
                        target_model="ground_plane_inverse_depth", plane_weight=0.5,
                    ),
                    "geom_vp_est_plane_invdepth": fit_ground_plane_assisted(
                        ref_r, ref_z, None, g_uv, g_r,
                        cal_vp if cal_vp.valid else make_default_calibration(w, h),
                        n_vp, d0_vp,
                        target_model="ground_plane_inverse_depth", plane_weight=0.5,
                    ),
                }

                for mname, fit in fits.items():
                    if not fit.valid:
                        per_trial_rows.append({
                            "scene_id": sc.scene_id, "budget_n": n_ref, "trial": tr,
                            "method": mname, "success": False, "failure_reason": fit.failure_reason,
                            "MAE": float("nan"), "RMSE": float("nan"), "AbsRel": float("nan"),
                            "SILog": float("nan"), "delta1": float("nan"), "delta2": float("nan"), "delta3": float("nan"),
                            "coverage": 0.0, "phys_refs": fit.physical_ref_count, "ground_refs": fit.ground_ref_count,
                        })
                        continue
                    z_pred, pred_ok = evaluate_depth_fit(raw, fit)
                    dm = compute_depth_metrics(z_pred, gt, valid_mask=(test_mask & pred_ok), min_depth=0.05, max_depth=50.0)
                    per_trial_rows.append({
                        "scene_id": sc.scene_id, "budget_n": n_ref, "trial": tr,
                        "method": mname, "success": dm["n_valid"] > 0, "failure_reason": "",
                        "MAE": dm["MAE"], "RMSE": dm["RMSE"], "AbsRel": dm["AbsRel"],
                        "SILog": dm["SILog"], "delta1": dm["delta1"], "delta2": dm["delta2"], "delta3": dm["delta3"],
                        "coverage": dm["coverage"], "phys_refs": fit.physical_ref_count, "ground_refs": fit.ground_ref_count,
                    })

    # --- E7: Dense per-image GT-assisted oracle alignment on identical test_mask ---
    oracle_rows = []
    for sc in scenes:
        raw = raw_map[sc.scene_id]
        gt = sc.depth_m
        test_mask = scene_splits[sc.scene_id]["test_mask"]
        r_t = raw[test_mask]
        z_t = gt[test_mask]

        fit_inv_o = fit_inverse_depth(r_t, z_t)
        fit_aff_o = fit_affine(r_t, z_t, polarity="inverse_depth")
        fit_sc_o = fit_scale_only(r_t, z_t, polarity="inverse_depth")

        # Median scaling on proxy d = 1/r
        good_med = np.isfinite(r_t) & (r_t > 1e-4)
        s_med = float(np.median(z_t[good_med] * r_t[good_med]))
        z_med = np.where(raw > 1e-4, s_med / np.maximum(raw, 1e-4), 0.0)
        dm_med = compute_depth_metrics(z_med, gt, valid_mask=test_mask & (raw > 1e-4))
        oracle_rows.append({"scene_id": sc.scene_id, "oracle": "median_scaling_proxy", **dm_med})

        for oname, ofit in [("oracle_dense_scale", fit_sc_o), ("oracle_dense_affine", fit_aff_o), ("oracle_dense_invdepth", fit_inv_o)]:
            if ofit.valid:
                zp, ok = evaluate_depth_fit(raw, ofit)
                dm = compute_depth_metrics(zp, gt, valid_mask=test_mask & ok)
                oracle_rows.append({"scene_id": sc.scene_id, "oracle": oname, **dm})

    # Save per-trial CSV & oracle CSV
    e4_csv = out_dir / "e3_e4_e5_trials_synthetic_rendered.csv"
    with open(e4_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_trial_rows)

    e7_csv = out_dir / "e7_oracle_synthetic_rendered.csv"
    with open(e7_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(oracle_rows[0].keys()))
        writer.writeheader()
        writer.writerows(oracle_rows)

    # Aggregate scene-level stats per (method, budget)
    agg_rows = []
    for mname in methods:
        for n_ref in budgets:
            sub = [r for r in per_trial_rows if r["method"] == mname and r["budget_n"] == n_ref]
            succ = [r for r in sub if r["success"] and math.isfinite(r["RMSE"])]
            # Scene-level means for proper scene-level bootstrap CI
            scene_rmses = []
            scene_absrels = []
            for sc in scenes:
                s_sub = [r for r in succ if r["scene_id"] == sc.scene_id]
                if s_sub:
                    scene_rmses.append(float(np.mean([r["RMSE"] for r in s_sub])))
                    scene_absrels.append(float(np.mean([r["AbsRel"] for r in s_sub])))
            ci_rmse = bootstrap_ci(scene_rmses, seed=seed)
            ci_abs = bootstrap_ci(scene_absrels, seed=seed)
            agg_rows.append({
                "method": mname,
                "budget_n": n_ref,
                "n_trials_total": len(sub),
                "n_trials_success": len(succ),
                "failure_rate": 1.0 - (len(succ) / max(1, len(sub))),
                "RMSE_mean": ci_rmse["mean"],
                "RMSE_std": ci_rmse["std"],
                "RMSE_ci_low": ci_rmse["ci_low"],
                "RMSE_ci_high": ci_rmse["ci_high"],
                "AbsRel_mean": ci_abs["mean"],
                "AbsRel_std": ci_abs["std"],
                "MAE_mean": float(np.mean([r["MAE"] for r in succ])) if succ else float("nan"),
                "SILog_mean": float(np.mean([r["SILog"] for r in succ])) if succ else float("nan"),
                "delta1_mean": float(np.mean([r["delta1"] for r in succ])) if succ else float("nan"),
                "delta2_mean": float(np.mean([r["delta2"] for r in succ])) if succ else float("nan"),
                "delta3_mean": float(np.mean([r["delta3"] for r in succ])) if succ else float("nan"),
            })

    agg_csv = out_dir / "e3_e4_e5_summary_synthetic_rendered.csv"
    with open(agg_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agg_rows)

    # Compute E4 G_ref and n*, S_ref between inverse_depth (baseline) vs geom_known_plane_invdepth
    n_star = {}
    for mname in ("inverse_depth", "geom_known_plane_invdepth", "geom_vp_est_plane_invdepth"):
        hits = [r["budget_n"] for r in agg_rows if r["method"] == mname and math.isfinite(r["RMSE_mean"]) and r["RMSE_mean"] <= target_rmse_m]
        n_star[mname] = min(hits) if hits else "NA"

    g_ref = {}
    for n_ref in budgets:
        base_r = next(r["RMSE_mean"] for r in agg_rows if r["method"] == "inverse_depth" and r["budget_n"] == n_ref)
        geom_r = next(r["RMSE_mean"] for r in agg_rows if r["method"] == "geom_known_plane_invdepth" and r["budget_n"] == n_ref)
        if math.isfinite(base_r) and math.isfinite(geom_r) and base_r > 0:
            g_ref[str(n_ref)] = (base_r - geom_r) / base_r * 100.0
        else:
            g_ref[str(n_ref)] = "NA"

    s_ref = "NA"
    if isinstance(n_star["inverse_depth"], int) and isinstance(n_star["geom_known_plane_invdepth"], int) and n_star["inverse_depth"] > 0:
        s_ref = (n_star["inverse_depth"] - n_star["geom_known_plane_invdepth"]) / float(n_star["inverse_depth"]) * 100.0

    # Paired Wilcoxon significance at n=2 and n=4
    sig_tests = {}
    for nb in (2, 4, 8):
        b_scene = [
            float(np.mean([r["RMSE"] for r in per_trial_rows if r["scene_id"] == sc.scene_id and r["method"] == "inverse_depth" and r["budget_n"] == nb and r["success"]]))
            for sc in scenes
        ]
        g_scene = [
            float(np.mean([r["RMSE"] for r in per_trial_rows if r["scene_id"] == sc.scene_id and r["method"] == "geom_known_plane_invdepth" and r["budget_n"] == nb and r["success"]]))
            for sc in scenes
        ]
        sig_tests[f"n={nb}"] = paired_significance(b_scene, g_scene)

    # Plot E4/E5 RMSE vs reference budget
    series = []
    for mname, label in [
        ("scale_only", "Scale-only (proxy d)"),
        ("affine", "Affine (proxy d)"),
        ("inverse_depth", "Inverse-depth (ref only)"),
        ("geom_known_plane_invdepth", "Inv-depth + Ground plane"),
        ("geom_vp_est_plane_invdepth", "Inv-depth + VP-plane"),
    ]:
        mrows = [r for r in agg_rows if r["method"] == mname and math.isfinite(r["RMSE_mean"])]
        series.append(LineSeries(
            label=label,
            x=[r["budget_n"] for r in mrows],
            y=[r["RMSE_mean"] for r in mrows],
            y_low=[r["RMSE_ci_low"] for r in mrows],
            y_high=[r["RMSE_ci_high"] for r in mrows],
        ))
    fig = save_line_plot(
        figures_dir / "e4_e5_rmse_vs_budget_synthetic",
        "E4/E5 Pilot (Synthetic Rendered Rooms): RMSE vs. Reference Budget",
        "Physical reference count n_r",
        "Held-out RMSE (m) [95% CI]",
        series,
    )

    nyu_ok, nyu_msg = ExternalDatasetStatus.check("nyu_depth_v2")
    kitti_ok, kitti_msg = ExternalDatasetStatus.check("kitti")
    return {
        "experiment": "E3_E4_E5_E7_PILOT",
        "dataset_scope": "synthetic_rendered (12 Manhattan rooms, real DA-V2 Small predictions)",
        "supervision_disclosure": {
            "references_only": "n_r physical depth pixels only",
            "geom_known_plane": "n_r physical depth pixels + known camera height h_c + known ground normal + 16 ground pixels",
            "geom_vp_est_plane": "n_r physical depth pixels + known camera height h_c + VP-estimated camera orientation + 16 ground pixels",
        },
        "n_star_at_0.5m": n_star,
        "G_ref_pct": g_ref,
        "S_ref_pct": s_ref,
        "paired_wilcoxon_inverse_vs_geom": sig_tests,
        "summary_rows": agg_rows,
        "oracle_summary": {
            oname: bootstrap_ci([r["RMSE"] for r in oracle_rows if r["oracle"] == oname], seed=seed)
            for oname in ("median_scaling_proxy", "oracle_dense_scale", "oracle_dense_affine", "oracle_dense_invdepth")
        },
        "external_datasets": {
            "nyu_depth_v2": {"available": nyu_ok, "detail": nyu_msg},
            "kitti": {"available": kitti_ok, "detail": kitti_msg},
        },
        "csvs": [str(e4_csv), str(agg_csv), str(e7_csv)],
        "figure": fig,
    }


def run_e6_audit(out_dir: pathlib.Path) -> Dict[str, Any]:
    """Honest availability, license, domain, and blocker audit for E6 zero-shot metric models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [
        {"model": "Depth-Anything-V2-Small-hf (relative)", "cached": True, "license": "Apache-2.0", "output": "Relative disparity (non-metric)", "status": "Available & evaluated"},
        {"model": "Depth-Anything-V2-Metric-Indoor/Outdoor", "cached": False, "license": "CC-BY-NC-4.0 (ViT-L) / Apache-2.0 (ViT-S)", "output": "Metric Z (m)", "status": "Blocked: checkpoint not cached; offline sandbox"},
        {"model": "ZoeDepth (NK/N/K)", "cached": False, "license": "MIT", "output": "Metric Z (m)", "status": "Blocked: weights & timm not installed offline"},
        {"model": "Depth Pro (Apple)", "cached": False, "license": "Apple Sample Code License", "output": "Metric Z (m) + focal", "status": "Blocked: checkpoint & package unavailable offline"},
        {"model": "UniDepth v1/v2", "cached": False, "license": "CC-BY-NC-4.0", "output": "Metric 3D points + K", "status": "Blocked: checkpoint & package unavailable offline"},
        {"model": "Metric3D v2", "cached": False, "license": "BSD-2-Clause", "output": "Metric Z (m) via canonical camera", "status": "Blocked: checkpoint & GPU unavailable"},
        {"model": "MoGe / MoGe-2", "cached": False, "license": "MIT", "output": "Affine-invariant 3D point map (metric in v2)", "status": "Blocked: checkpoint unavailable offline"},
    ]
    res = {
        "experiment": "E6",
        "status": "Blocked",
        "reason": "Offline environment with CPU-only PyTorch and no cached external metric-depth checkpoints; published numbers are NOT substituted for measured runs.",
        "models": models,
    }
    (out_dir / "e6_metric_baselines_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_e9_latency(
    out_dir: pathlib.Path,
    resolutions: List[List[int]],
    warmup: int = 3,
    runs: int = 12,
) -> Dict[str, Any]:
    """E9 CPU latency, unique inference FPS, and peak RSS across resolutions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = DepthModelRunner(inference_size=224, threads=4)
    img = cv2.imread(str(ROOT / "texture" / "input.jpg"))
    proc = psutil.Process()

    raw_rows = []
    summary_rows = []
    for w, h in resolutions:
        rgb = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        cal = make_default_calibration(w, h, "bench_cpu")
        uu, vv = np.meshgrid(np.arange(0, w, 3, dtype=np.float64), np.arange(0, h, 3, dtype=np.float64))

        for _ in range(warmup):
            _ = runner.predict(rgb)

        inf_ms_list, e2e_ms_list, rss_mb_list = [], [], []
        for idx in range(runs):
            t0 = time.perf_counter()
            raw, inf_ms = runner.predict(rgb)
            # Include M1/M2 float32 back-projection (stride 3 matching live_cloud)
            sub_r = raw[::3, ::3]
            _ = backproject_points(uu, vv, np.maximum(0.1, sub_r.astype(np.float64)), cal, to_opengl=True)
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            inf_ms_list.append(inf_ms)
            e2e_ms_list.append(e2e_ms)
            rss_mb_list.append(rss_mb)
            raw_rows.append({
                "device": "CPU",
                "resolution": f"{w}x{h}",
                "run_idx": idx,
                "timestamp_s": time.perf_counter(),
                "inference_ms": inf_ms,
                "end_to_end_ms": e2e_ms,
                "unique_inference_fps": 1000.0 / inf_ms,
                "rss_mb": rss_mb,
            })

        summary_rows.append({
            "device": "CPU",
            "resolution": f"{w}x{h}",
            "runs": runs,
            "inf_mean_ms": float(np.mean(inf_ms_list)),
            "inf_std_ms": float(np.std(inf_ms_list, ddof=1)),
            "inf_p95_ms": float(np.percentile(inf_ms_list, 95.0)),
            "e2e_mean_ms": float(np.mean(e2e_ms_list)),
            "e2e_p95_ms": float(np.percentile(e2e_ms_list, 95.0)),
            "unique_fps_mean": float(1000.0 / np.mean(inf_ms_list)),
            "peak_rss_mb": float(np.max(rss_mb_list)),
        })

    raw_csv = out_dir / "e9_latency_raw_timestamps.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    sum_csv = out_dir / "e9_latency_summary.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    return {
        "experiment": "E9",
        "cpu_summary": summary_rows,
        "gpu_status": "Blocked: no CUDA GPU available (torch.cuda.is_available() == False)",
        "csvs": [str(raw_csv), str(sum_csv)],
    }


def run_e10_temporal_pilot(
    out_dir: pathlib.Path,
    n_frames: int = 20,
    seed: int = 20261209,
) -> Dict[str, Any]:
    """E10 static-scene temporal stability replay pilot (real DA-V2 Small + simulated camera shot noise)
    PLUS forensic audit of the baseline uncommitted terravue_scaled_depth.csv.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = DepthModelRunner(inference_size=224, threads=4)
    base_bgr = cv2.resize(cv2.imread(str(ROOT / "texture" / "input.jpg")), (320, 240))
    rng = np.random.default_rng(seed)

    # Collect unique raw frames from static scene with realistic tiny sensor noise (sigma=2 DN)
    raw_seq = []
    for _ in range(n_frames):
        noisy = np.clip(base_bgr.astype(np.float32) + rng.normal(0.0, 2.0, size=base_bgr.shape), 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB)
        raw, _ = runner.predict(rgb)
        raw_seq.append(raw)

    modes = ["legacy_percentile", "raw", "fixed_reference", "smoothed"]
    rows = []
    for mode in modes:
        norm = DepthDisplayNormalizer(mode=mode, fixed_low=0.0, fixed_high=4.0, ema_alpha=0.25)
        series_maps = []
        centers = []
        h, w = raw_seq[0].shape
        for r in raw_seq:
            sr = norm.smooth_raw(r)
            if mode == "raw":
                val_map = sr.astype(np.float64)
            else:
                u8, _, _ = norm.to_uint8(sr)
                # Map uint8 back to [1, 10] AU matching baseline CSV semantics
                val_map = 10.0 - (u8.astype(np.float64) / 255.0) * 9.0
            series_maps.append(val_map)
            centers.append(float(val_map[h // 2, w // 2]))

        diffs = [float(np.mean(np.abs(series_maps[t] - series_maps[t - 1]))) for t in range(1, len(series_maps))]
        zc = float(np.mean(centers))
        sig_c = float(np.std(centers))
        cv_c = (sig_c / abs(zc) * 100.0) if abs(zc) > 1e-9 else 0.0
        rows.append({
            "mode": mode,
            "units": "raw_r" if mode == "raw" else "AU",
            "unique_frames": len(raw_seq),
            "E_t_mean": float(np.mean(diffs)),
            "Z_c_mean": zc,
            "sigma_c": sig_c,
            "CV_c_pct": cv_c,
        })

    # Audit baseline uncommitted terravue_scaled_depth.csv
    baseline_csv_audit: Dict[str, Any] = {"found": False}
    base_csv_path = ROOT / "terravue_scaled_depth.csv"
    if base_csv_path.exists():
        import pandas as pd

        df = pd.read_csv(base_csv_path)
        for col in ("center_scaled_depth_au", "mean_scaled_depth_au", "model_fps"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["center_scaled_depth_au", "mean_scaled_depth_au", "model_fps"]).reset_index(drop=True)
        # Detect repeated rows where center_scaled_depth_au, mean_scaled_depth_au, and model_fps are identical to prior row
        is_repeat = (
            (df["center_scaled_depth_au"].diff().fillna(1.0) == 0.0)
            & (df["mean_scaled_depth_au"].diff().fillna(1.0) == 0.0)
            & (df["model_fps"].diff().fillna(1.0) == 0.0)
        )
        uniq = df[~is_repeat]
        c_u = uniq["center_scaled_depth_au"].to_numpy()
        baseline_csv_audit = {
            "found": True,
            "total_rows": int(len(df)),
            "unique_inference_rows_est": int(len(uniq)),
            "duplicate_fraction_pct": float(is_repeat.mean() * 100.0),
            "unique_center_au_mean": float(np.mean(c_u)),
            "unique_center_au_std": float(np.std(c_u)),
            "unique_center_au_cv_pct": float(np.std(c_u) / max(1e-6, abs(np.mean(c_u))) * 100.0),
        }

    csv_path = out_dir / "e10_temporal_stability_pilot.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return {
        "experiment": "E10_PILOT",
        "status": "In progress (replay pilot done; 60-120s live webcam sequence pending webcam access)",
        "replay_rows": rows,
        "baseline_csv_forensic_audit": baseline_csv_audit,
        "csv": str(csv_path),
    }


def run_ablations_and_r(
    out_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    figures_dir: pathlib.Path,
    seed: int = 20261209,
) -> Dict[str, Any]:
    """Runs Gate 3 (A1-A8) and Gate 4 (R1, R3, R4, R5, R6) on controlled rendered rooms + real SegFormer/DA-V2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = generate_synthetic_suite(n_scenes=12, width=320, height=240, seed=seed)
    raw_map = _get_or_compute_cached_raw(scenes, cache_dir)
    rng = np.random.default_rng(seed)

    # Load SegFormer-b2 for A7 semantic segmentation
    seg_proc = SegformerImageProcessor.from_pretrained(SEG_MODEL_ID, local_files_only=True)
    seg_model = SegformerForSemanticSegmentation.from_pretrained(SEG_MODEL_ID, local_files_only=True).eval()

    ablation_rows = []
    r1_rows = []
    r5_rows = []

    for sc in scenes:
        raw = raw_map[sc.scene_id]
        gt = sc.depth_m
        h, w = gt.shape
        valid = sc.valid_mask
        cal_default = make_default_calibration(w, h, sc.scene_id)
        cal_true = make_checkerboard_calibration(
            float(sc.K[0, 0]), float(sc.K[1, 1]), float(sc.K[0, 2]), float(sc.K[1, 2]), w, h, sc.scene_id
        )
        vps_manual = np.vstack([estimate_vanishing_point_svd(sc.segments_gt_by_axis[ax]) for ax in range(3)])
        cal_vp = calibrate_from_vps(vps_manual, w, h, camera_id=sc.scene_id)

        # Disjoint fit (n=4) and test (400 px)
        coords = np.argwhere(valid)
        perm = rng.permutation(len(coords))
        test_c = coords[perm[:400]]
        fit_c = coords[perm[400:404]]
        test_mask = np.zeros_like(valid)
        test_mask[test_c[:, 0], test_c[:, 1]] = True
        g_coords = np.argwhere(sc.ground_mask & (~test_mask))
        g_sel = g_coords[rng.choice(len(g_coords), size=min(16, len(g_coords)), replace=False)]
        g_uv = np.column_stack([g_sel[:, 1], g_sel[:, 0]])
        g_r = raw[g_sel[:, 0], g_sel[:, 1]]

        # SegFormer segmentation for A7
        with torch.inference_mode():
            seg_inp = seg_proc(images=sc.rgb, return_tensors="pt")
            logits = seg_model(**seg_inp).logits
            seg_up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            seg_pred = seg_up.argmax(dim=1).squeeze().cpu().numpy()

        # A1-A3: Scale-invariant geometric metrics (SILog) & backprojected 3D PC alignment (oracle-aligned for geometry comparison only)
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        gt_pc = backproject_points(uu[test_mask], vv[test_mask], gt[test_mask], cal_true, to_opengl=False)

        # Relative proxy d = 1 / max(r, 1e-4)
        d_proxy = np.where(raw > 1e-4, 1.0 / np.maximum(raw, 1e-4), np.nan)
        for aid, cal_used in [("A1_default_K", cal_default), ("A2_true_K", cal_true), ("A3_vp_K", cal_vp if cal_vp.valid else cal_default)]:
            # Compute SILog (scale-invariant) and oracle-scaled 3D Chamfer distance
            dm_rel = compute_depth_metrics(d_proxy, gt, valid_mask=test_mask & np.isfinite(d_proxy))
            # Scale proxy by median to isolate K effect on 3D shape (labeled oracle scale alignment)
            s_med = float(np.median(gt[test_mask & np.isfinite(d_proxy)] / d_proxy[test_mask & np.isfinite(d_proxy)]))
            pc_pred = backproject_points(
                uu[test_mask & np.isfinite(d_proxy)],
                vv[test_mask & np.isfinite(d_proxy)],
                s_med * d_proxy[test_mask & np.isfinite(d_proxy)],
                cal_used,
                to_opengl=False,
            )
            pc_m = compute_pointcloud_metrics(pc_pred, gt_pc, tau=0.25, max_points=400, seed=seed)
            ablation_rows.append({
                "scene_id": sc.scene_id, "config": aid, "metric_type": "scale_invariant_oracle_3d",
                "SILog": dm_rel["SILog"], "RMSE": float("nan"), "AbsRel": float("nan"),
                "CD_squared": pc_m["CD_squared"], "F@0.25": pc_m["F@0.25"],
            })

        # A4 (1 ref scale-only), A5 (4 ref affine), A6 (+ ground plane), A7 (+ SegFormer reg), A8 (+ uncertainty)
        r1 = raw[fit_c[:1, 0], fit_c[:1, 1]]
        z1 = gt[fit_c[:1, 0], fit_c[:1, 1]]
        f_a4 = fit_scale_only(r1, z1, polarity="inverse_depth")

        r4 = raw[fit_c[:, 0], fit_c[:, 1]]
        z4 = gt[fit_c[:, 0], fit_c[:, 1]]
        f_a5 = fit_inverse_depth(r4, z4)
        f_a6 = fit_ground_plane_assisted(r4, z4, None, g_uv, g_r, cal_true, sc.plane_normal_cv, sc.plane_d0)

        for aid, fit_obj, use_sem in [
            ("A4_1ref_scale", f_a4, False),
            ("A5_4ref_invdepth", f_a5, False),
            ("A6_ground_plane", f_a6, False),
            ("A7_sem_reg", f_a6, True),
        ]:
            if not fit_obj.valid:
                ablation_rows.append({
                    "scene_id": sc.scene_id, "config": aid, "metric_type": "metric",
                    "SILog": float("nan"), "RMSE": float("nan"), "AbsRel": float("nan"),
                    "CD_squared": float("nan"), "F@0.25": float("nan"),
                })
                continue
            z_p, ok_p = evaluate_depth_fit(raw, fit_obj)
            if use_sem:
                z_p = semantic_regularize_depth(z_p, sc.rgb, seg_pred, alpha=0.015, beta=4.0, iterations=4)
            dm = compute_depth_metrics(z_p, gt, valid_mask=test_mask & ok_p)
            pc_p = backproject_points(uu[test_mask & ok_p], vv[test_mask & ok_p], z_p[test_mask & ok_p], cal_true, to_opengl=False)
            pc_m = compute_pointcloud_metrics(pc_p, gt_pc, tau=0.25, max_points=400, seed=seed)
            ablation_rows.append({
                "scene_id": sc.scene_id, "config": aid, "metric_type": "metric",
                "SILog": dm["SILog"], "RMSE": dm["RMSE"], "AbsRel": dm["AbsRel"],
                "CD_squared": pc_m["CD_squared"], "F@0.25": pc_m["F@0.25"],
            })
            if aid == "A6_ground_plane":
                r1_rows.append({"scene_id": sc.scene_id, "config": "A6_metric_true_K", **pc_m})

        # A8 + R5: Uncertainty propagation & coverage validation
        if f_a6.valid:
            z_u, sig_z, u3d = propagate_depth_and_3d_uncertainty(raw, f_a6, cal_true, sigma_raw=0.05)
            um = compute_uncertainty_metrics(z_u, gt, sig_z, valid_mask=test_mask)
            r5_rows.append({"scene_id": sc.scene_id, "mean_U_3d_m": float(np.mean(u3d[test_mask])), **um})
            ablation_rows.append({
                "scene_id": sc.scene_id, "config": "A8_uncertainty", "metric_type": "metric_uncertainty",
                "SILog": float("nan"), "RMSE": float(math.sqrt(np.mean((z_u[test_mask] - gt[test_mask]) ** 2))),
                "AbsRel": float(np.mean(np.abs(z_u[test_mask] - gt[test_mask]) / gt[test_mask])),
                "CD_squared": float("nan"), "F@0.25": float("nan"),
            })

    # --- R3 & R4: Controlled failure cases (non-Manhattan, sky/uniform, tilted horizon, reflective/low-texture) ---
    runner = DepthModelRunner()
    failures_dir = out_dir / "failure_examples"
    failures_dir.mkdir(parents=True, exist_ok=True)
    failure_cases = []

    # Case 1: Synthetic non-Manhattan / low-texture curved / uniform sky-like scene
    low_tex = np.full((240, 320, 3), 210, dtype=np.uint8)
    low_tex[120:, :, :] = 180
    vps_lt, meta_lt = auto_extract_manhattan_vps_lsd(cv2.cvtColor(low_tex, cv2.COLOR_RGB2BGR), seed=seed)
    raw_lt, _ = runner.predict(low_tex)
    cv2.imwrite(str(failures_dir / "r4_low_texture_sky_rgb.png"), cv2.cvtColor(low_tex, cv2.COLOR_RGB2BGR))
    failure_cases.append({
        "case": "low_texture_uniform_sky",
        "failed_module": "VP calibration & DA-V2 depth contrast",
        "reason": meta_lt.get("reason", "Insufficient segments"),
        "raw_depth_range": float(np.max(raw_lt) - np.min(raw_lt)),
    })

    # Case 2: Tilted horizon / strong roll (38 deg) with upright ground-plane prior mismatch
    sc_tilt = generate_synthetic_manhattan_scene(
        "r4_tilted_38deg", 320, 240, 280.0, 280.0, 160.0, 120.0,
        yaw_deg=15.0, pitch_deg=-10.0, roll_deg=38.0, seed=seed + 99,
    )
    raw_tilt, _ = runner.predict(sc_tilt.rgb)
    cal_tilt = make_checkerboard_calibration(280.0, 280.0, 160.0, 120.0, 320, 240, "tilt")
    g_t = np.argwhere(sc_tilt.ground_mask)
    g_t_sel = g_t[rng.choice(len(g_t), size=min(16, len(g_t)), replace=False)]
    # Deliberately apply un-rotated upright plane normal [0, 1, 0] to demonstrate tilted-horizon failure
    fit_bad_plane = fit_ground_plane_assisted(
        raw_tilt[120:122, 160], sc_tilt.depth_m[120:122, 160], None,
        np.column_stack([g_t_sel[:, 1], g_t_sel[:, 0]]), raw_tilt[g_t_sel[:, 0], g_t_sel[:, 1]],
        cal_tilt, np.array([0.0, 1.0, 0.0]), -sc_tilt.camera_height_m,
    )
    z_tilt, ok_tilt = evaluate_depth_fit(raw_tilt, fit_bad_plane) if fit_bad_plane.valid else (np.zeros_like(raw_tilt), np.zeros_like(sc_tilt.valid_mask))
    dm_tilt = compute_depth_metrics(z_tilt, sc_tilt.depth_m, valid_mask=sc_tilt.valid_mask & ok_tilt)
    cv2.imwrite(str(failures_dir / "r4_tilted_horizon_38deg_rgb.png"), sc_tilt.bgr)
    failure_cases.append({
        "case": "tilted_horizon_wrong_plane_normal",
        "failed_module": "Ground-plane constrained calibration",
        "reason": "38 deg camera roll violates upright ground-plane prior",
        "RMSE_m": dm_tilt["RMSE"],
    })

    # Case 3: Real texture/input.jpg outdoor sky/distant region zero-disparity clipping
    real_bgr = cv2.resize(cv2.imread(str(ROOT / "texture" / "input.jpg")), (320, 240))
    raw_real, _ = runner.predict(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB))
    vps_real, meta_real = auto_extract_manhattan_vps_lsd(real_bgr, seed=seed)
    cv2.imwrite(str(failures_dir / "r4_real_input_sky_clipping_rgb.png"), real_bgr)
    failure_cases.append({
        "case": "real_outdoor_sky_zero_disparity",
        "failed_module": "Depth proxy 1/r & automatic LSD VP",
        "reason": f"zero_disparity_frac={float(np.mean(raw_real <= 1e-4)):.3f}; auto_vp={meta_real.get('reason')}",
        "zero_disparity_frac": float(np.mean(raw_real <= 1e-4)),
    })

    abl_csv = out_dir / "a1_a8_ablations_synthetic_rendered.csv"
    with open(abl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    r5_csv = out_dir / "r5_uncertainty_validation.csv"
    with open(r5_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(r5_rows[0].keys()))
        writer.writeheader()
        writer.writerows(r5_rows)

    abl_summary = {}
    for cfg in ["A1_default_K", "A2_true_K", "A3_vp_K", "A4_1ref_scale", "A5_4ref_invdepth", "A6_ground_plane", "A7_sem_reg", "A8_uncertainty"]:
        sub = [r for r in ablation_rows if r["config"] == cfg]
        abl_summary[cfg] = {
            "n": len(sub),
            "RMSE": bootstrap_ci([r["RMSE"] for r in sub], seed=seed),
            "AbsRel": bootstrap_ci([r["AbsRel"] for r in sub], seed=seed),
            "SILog": bootstrap_ci([r["SILog"] for r in sub], seed=seed),
            "CD_squared": bootstrap_ci([r["CD_squared"] for r in sub], seed=seed),
            "F@0.25": bootstrap_ci([r["F@0.25"] for r in sub], seed=seed),
        }

    r5_summary = {
        "NLL": bootstrap_ci([r["NLL"] for r in r5_rows], seed=seed),
        "C95": bootstrap_ci([r["C95"] for r in r5_rows], seed=seed),
        "E_coverage": bootstrap_ci([r["E_coverage"] for r in r5_rows], seed=seed),
        "W95": bootstrap_ci([r["W95"] for r in r5_rows], seed=seed),
    }

    return {
        "ablations_summary": abl_summary,
        "r1_pointcloud_summary": {
            "CD_squared": bootstrap_ci([r["CD_squared"] for r in r1_rows], seed=seed),
            "F@0.25": bootstrap_ci([r["F@0.25"] for r in r1_rows], seed=seed),
        },
        "r5_uncertainty_summary": r5_summary,
        "r4_failure_cases": failure_cases,
        "csvs": [str(abl_csv), str(r5_csv)],
    }
