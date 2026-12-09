"""Canonical evaluation metrics and paired statistical inference for TerraVue
(Paper Section XV, Eq. 312-365).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon


def compute_depth_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    min_depth: float = 1e-3,
    max_depth: float = 100.0,
) -> Dict[str, float]:
    """Depth metrics (Eq. 312-319).

    SILog convention: 100 * sqrt(mean(g^2) - mean(g)^2) where g = log(Zhat) - log(Z),
    matching Paper Eq. (316)-(317) (Eigen et al. scale-invariant log RMSE * 100).
    """
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(g) & (g > min_depth) & (g <= max_depth) & (p > min_depth)
    if valid_mask is not None:
        mask = mask & np.asarray(valid_mask, dtype=bool)
    n_valid = int(np.sum(mask))
    if n_valid == 0:
        return {
            "n_valid": 0,
            "coverage": 0.0,
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "AbsRel": float("nan"),
            "SqRel": float("nan"),
            "SILog": float("nan"),
            "delta1": float("nan"),
            "delta2": float("nan"),
            "delta3": float("nan"),
            "BD": float("nan"),
        }

    total_target = int(np.sum(np.isfinite(g) & (g > min_depth) & (g <= max_depth)))
    coverage = float(n_valid) / float(max(1, total_target))
    p_v = p[mask]
    g_v = g[mask]
    diff = p_v - g_v
    mae = float(np.mean(np.abs(diff)))
    rmse = float(math.sqrt(np.mean(diff * diff)))
    abs_rel = float(np.mean(np.abs(diff) / g_v))
    sq_rel = float(np.mean((diff * diff) / g_v))
    log_diff = np.log(p_v) - np.log(g_v)
    silog = float(100.0 * math.sqrt(max(0.0, float(np.mean(log_diff ** 2) - (np.mean(log_diff) ** 2)))))
    ratio = np.maximum(p_v / g_v, g_v / p_v)
    d1 = float(np.mean(ratio < 1.25))
    d2 = float(np.mean(ratio < (1.25 ** 2)))
    d3 = float(np.mean(ratio < (1.25 ** 3)))
    bd = float(np.mean(diff))
    return {
        "n_valid": n_valid,
        "coverage": coverage,
        "MAE": mae,
        "RMSE": rmse,
        "AbsRel": abs_rel,
        "SqRel": sq_rel,
        "SILog": silog,
        "delta1": d1,
        "delta2": d2,
        "delta3": d3,
        "BD": bd,
    }


def rotation_geodesic_deg(R_hat: np.ndarray, R_gt: np.ndarray, resolve_sign_perm: bool = True) -> float:
    """Minimum geodesic rotation error in degrees (Eq. 322).

    If resolve_sign_perm=True, resolves axis permutation & sign ambiguity among
    the 24 proper signed permutations (octahedral group O) so unordered Manhattan
    VP axes from automatic detectors are matched fairly to ground-truth axes.
    """
    best_deg = 180.0
    if not resolve_sign_perm:
        tr = float(np.trace(R_hat @ R_gt.T))
        cos_a = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
        return math.degrees(math.acos(cos_a))

    from itertools import permutations, product

    for perm in permutations((0, 1, 2)):
        for signs in product((-1.0, 1.0), repeat=3):
            P = np.zeros((3, 3), dtype=np.float64)
            for j in range(3):
                P[perm[j], j] = signs[j]
            if np.linalg.det(P) < 0.0:
                continue
            R_aligned = R_hat @ P
            tr = float(np.trace(R_aligned @ R_gt.T))
            cos_a = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
            deg = math.degrees(math.acos(cos_a))
            if deg < best_deg:
                best_deg = deg
    return best_deg


def compute_vp_and_calib_metrics(
    f_hat: float,
    c_hat: Tuple[float, float],
    R_hat_cv: np.ndarray,
    vps_hat: Optional[np.ndarray],
    f_gt: Optional[float],
    c_gt: Optional[Tuple[float, float]],
    R_gt_cv: Optional[np.ndarray],
    vps_gt: Optional[np.ndarray],
    K_gt: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["E_f_pct"] = abs(f_hat - f_gt) / f_gt * 100.0 if (f_gt and f_gt > 0) else float("nan")
    out["E_c_px"] = (
        math.hypot(c_hat[0] - c_gt[0], c_hat[1] - c_gt[1]) if c_gt is not None else float("nan")
    )
    out["E_R_deg"] = (
        rotation_geodesic_deg(R_hat_cv, R_gt_cv, resolve_sign_perm=True)
        if R_gt_cv is not None
        else float("nan")
    )
    out["E_rot"] = float(np.linalg.norm(R_hat_cv.T @ R_hat_cv - np.eye(3), ord="fro"))
    out["E_det"] = abs(float(np.linalg.det(R_hat_cv)) - 1.0)

    if vps_hat is not None and vps_gt is not None and K_gt is not None:
        K_inv = np.linalg.inv(K_gt)
        dirs_gt = []
        for v in vps_gt:
            d = K_inv @ np.asarray(v, dtype=np.float64)
            dirs_gt.append(d / max(1e-12, float(np.linalg.norm(d))))
        K_hat = np.array([[f_hat, 0.0, c_hat[0]], [0.0, f_hat, c_hat[1]], [0.0, 0.0, 1.0]])
        K_hat_inv = np.linalg.inv(K_hat)
        dirs_hat = []
        for v in vps_hat:
            d = K_hat_inv @ np.asarray(v, dtype=np.float64)
            dirs_hat.append(d / max(1e-12, float(np.linalg.norm(d))))

        # Match each GT VP to closest estimated VP direction
        ang_errs = []
        px_errs = []
        used = set()
        for i, dg in enumerate(dirs_gt):
            best_j = None
            best_ang = 1e9
            for j, dh in enumerate(dirs_hat):
                if j in used:
                    continue
                ang = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(np.dot(dg, dh)))))))
                if ang < best_ang:
                    best_ang = ang
                    best_j = j
            if best_j is not None:
                used.add(best_j)
                ang_errs.append(best_ang)
                vg = vps_gt[i]
                vh = vps_hat[best_j]
                if abs(vg[2]) > 1e-5 and abs(vh[2]) > 1e-5:
                    px_errs.append(float(np.linalg.norm(vg[:2] / vg[2] - vh[:2] / vh[2])))
        out["E_angle_deg"] = float(np.mean(ang_errs)) if ang_errs else float("nan")
        out["E_VP_px"] = float(np.mean(px_errs)) if len(px_errs) == len(vps_gt) else float("nan")
    else:
        out["E_angle_deg"] = float("nan")
        out["E_VP_px"] = float("nan")
    return out


def compute_pointcloud_metrics(
    pts_pred: np.ndarray,
    pts_gt: np.ndarray,
    tau: float = 0.1,
    max_points: int = 10000,
    seed: int = 0,
) -> Dict[str, float]:
    """Symmetric squared Chamfer Distance (Eq. 330), unsquared CD, and F-score@tau (Eq. 331-333)."""
    if len(pts_pred) == 0 or len(pts_gt) == 0:
        return {
            "CD_squared": float("nan"),
            "CD_unsquared": float("nan"),
            f"Precision@{tau}": float("nan"),
            f"Recall@{tau}": float("nan"),
            f"F@{tau}": float("nan"),
        }
    rng = np.random.default_rng(seed)
    P = pts_pred[rng.choice(len(pts_pred), min(len(pts_pred), max_points), replace=False)]
    Q = pts_gt[rng.choice(len(pts_gt), min(len(pts_gt), max_points), replace=False)]

    tree_q = cKDTree(Q)
    tree_p = cKDTree(P)
    d_pq, _ = tree_q.query(P, k=1)
    d_qp, _ = tree_p.query(Q, k=1)

    cd_sq = float(np.mean(d_pq ** 2) + np.mean(d_qp ** 2))
    cd_lin = float(0.5 * (np.mean(d_pq) + np.mean(d_qp)))
    prec = float(np.mean(d_pq < tau))
    rec = float(np.mean(d_qp < tau))
    f_score = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "CD_squared": cd_sq,
        "CD_unsquared": cd_lin,
        f"Precision@{tau}": prec,
        f"Recall@{tau}": rec,
        f"F@{tau}": f_score,
    }


def compute_uncertainty_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    sigma: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Gaussian NLL, empirical 95% coverage C95, coverage error, and W95 (Eq. 360-363)."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(g) & np.isfinite(s) & (s > 1e-8)
    if valid_mask is not None:
        mask = mask & np.asarray(valid_mask, dtype=bool)
    if not np.any(mask):
        return {"NLL": float("nan"), "C95": float("nan"), "E_coverage": float("nan"), "W95": float("nan")}
    err = p[mask] - g[mask]
    sv = s[mask]
    nll = float(0.5 * np.mean(np.log(2.0 * math.pi * sv * sv) + (err * err) / (sv * sv)))
    c95 = float(np.mean(np.abs(err) <= 1.96 * sv))
    e_cov = abs(c95 - 0.95)
    w95 = float(3.92 * np.mean(sv))
    return {"NLL": nll, "C95": c95, "E_coverage": e_cov, "W95": w95}


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = arr[rng.integers(0, len(arr), size=len(arr))]
        means[b] = float(np.mean(sample))
    lo = float(np.percentile(means, 100.0 * (alpha * 0.5)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha * 0.5)))
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
    }


def paired_significance(
    baseline_vals: Sequence[float],
    method_vals: Sequence[float],
) -> Dict[str, float]:
    a = np.asarray(baseline_vals, dtype=np.float64)
    b = np.asarray(method_vals, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return {"n": int(len(a)), "diff_mean": float("nan"), "wilcoxon_p": float("nan")}
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"n": int(len(a)), "diff_mean": 0.0, "wilcoxon_p": 1.0}
    stat, p_val = wilcoxon(a, b, zero_method="wilcox")
    return {
        "n": int(len(a)),
        "diff_mean": float(np.mean(diff)),
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(p_val),
    }
