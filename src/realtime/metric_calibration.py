"""Production calibration, metric depth fitting, display normalization, and
uncertainty propagation module shared between TerraVue live worker and
evaluation pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import json
import math

import cv2
import numpy as np


@dataclass
class CameraCalibration:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    skew: float = 0.0
    R_gl: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    source: str = "default_approx"
    camera_id: str = "default"
    valid: bool = False
    used_prior: bool = True
    has_valid_intrinsics: bool = True
    has_valid_rotation: bool = False
    metric_scale_valid: bool = False
    orthogonality_residual_deg: float = 0.0
    orthogonality_residual_before_ortho: float = 0.0
    rotation_ortho_error_frob: float = 0.0
    rotation_det_error: float = 0.0
    focal_uncertainty_px: float = 0.0
    principal_uncertainty_px: float = 0.0
    rotation_uncertainty_deg: float = 0.0
    status: str = "Not calibrated"

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, self.skew, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def K_inv(self) -> np.ndarray:
        return np.linalg.inv(self.K)

    @property
    def R_cv(self) -> np.ndarray:
        S = np.diag([1.0, -1.0, -1.0])
        return S @ self.R_gl

    def to_dict(self) -> Dict[str, object]:
        return {
            "camera_id": self.camera_id,
            "source": self.source,
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "skew": float(self.skew),
            "valid": bool(self.valid),
            "used_prior": bool(self.used_prior),
            "metric_scale_valid": False,
            "orthogonality_residual_deg": float(self.orthogonality_residual_deg),
            "R_gl": self.R_gl.tolist(),
        }

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)


def make_default_calibration(
    width: int, height: int, camera_id: str = "default"
) -> CameraCalibration:
    f = float(width) * 0.9 if width > 0 else 576.0
    cx = float(width) * 0.5 if width > 0 else 320.0
    cy = float(height) * 0.5 if height > 0 else 240.0
    return CameraCalibration(
        fx=f,
        fy=f,
        cx=cx,
        cy=cy,
        width=width,
        height=height,
        source="default_approx",
        camera_id=camera_id,
        valid=False,
        used_prior=True,
        focal_uncertainty_px=0.25 * f,
        principal_uncertainty_px=max(10.0, 0.05 * width),
        status="Default approximate intrinsics (0.9 * width)",
    )


def make_checkerboard_calibration(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    camera_id: str,
    reprojection_err_px: float = 0.0,
) -> CameraCalibration:
    valid = (
        width > 0
        and height > 0
        and fx > 1.0
        and fy > 1.0
        and math.isfinite(fx)
        and math.isfinite(fy)
        and math.isfinite(cx)
        and math.isfinite(cy)
    )
    return CameraCalibration(
        fx=float(fx),
        fy=float(fy),
        cx=float(cx),
        cy=float(cy),
        width=int(width),
        height=int(height),
        source="checkerboard",
        camera_id=camera_id,
        valid=valid,
        used_prior=False,
        has_valid_intrinsics=valid,
        focal_uncertainty_px=max(0.5, 2.0 * reprojection_err_px),
        principal_uncertainty_px=max(0.5, 2.0 * reprojection_err_px),
        status="Independent checkerboard intrinsics" if valid else "Invalid checkerboard intrinsics",
    )


def rescale_calibration(
    cal: CameraCalibration,
    new_width: int,
    new_height: int,
    crop_x: int = 0,
    crop_y: int = 0,
    crop_width: int = 0,
    crop_height: int = 0,
) -> CameraCalibration:
    if new_width <= 0 or new_height <= 0:
        return cal
    src_w = crop_width if crop_width > 0 else cal.width
    src_h = crop_height if crop_height > 0 else cal.height
    if src_w <= 0 or src_h <= 0:
        return cal
    sx = float(new_width) / float(src_w)
    sy = float(new_height) / float(src_h)
    return CameraCalibration(
        fx=cal.fx * sx,
        fy=cal.fy * sy,
        cx=(cal.cx - crop_x) * sx,
        cy=(cal.cy - crop_y) * sy,
        width=int(new_width),
        height=int(new_height),
        skew=cal.skew * sx,
        R_gl=cal.R_gl.copy(),
        source=cal.source,
        camera_id=cal.camera_id,
        valid=cal.valid,
        used_prior=cal.used_prior,
        has_valid_intrinsics=cal.has_valid_intrinsics,
        has_valid_rotation=cal.has_valid_rotation,
        metric_scale_valid=False,
        orthogonality_residual_deg=cal.orthogonality_residual_deg,
        orthogonality_residual_before_ortho=cal.orthogonality_residual_before_ortho,
        rotation_ortho_error_frob=cal.rotation_ortho_error_frob,
        rotation_det_error=cal.rotation_det_error,
        focal_uncertainty_px=cal.focal_uncertainty_px * 0.5 * (sx + sy),
        principal_uncertainty_px=cal.principal_uncertainty_px * 0.5 * (sx + sy),
        rotation_uncertainty_deg=cal.rotation_uncertainty_deg,
        status=cal.status,
    )


def can_apply_calibration(
    cal: CameraCalibration, target_camera_id: str, target_w: int, target_h: int
) -> Tuple[bool, str]:
    if not cal.has_valid_intrinsics:
        return False, "Calibration lacks valid intrinsics"
    src_id = cal.camera_id or "default"
    dst_id = target_camera_id or "default"
    if src_id != dst_id and src_id != "default" and dst_id != "default":
        return False, f"Camera mismatch: '{src_id}' != '{dst_id}'"
    if target_w <= 0 or target_h <= 0:
        return False, "Invalid target resolution"
    return True, "Compatible"


def estimate_vanishing_point_svd(
    segments: Sequence[Sequence[Sequence[float]]],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Homogeneous least-squares VP via right singular vector (Paper Eq. 18-20)."""
    if len(segments) < 2:
        return np.zeros(3, dtype=np.float64)
    lines = []
    for idx, seg in enumerate(segments):
        p1 = np.array([seg[0][0], seg[0][1], 1.0], dtype=np.float64)
        p2 = np.array([seg[1][0], seg[1][1], 1.0], dtype=np.float64)
        l = np.cross(p1, p2)
        ln = np.linalg.norm(l[:2])
        if ln < 1e-8 or not np.isfinite(ln):
            continue
        l = l / np.linalg.norm(l)
        w = 1.0 if weights is None else max(0.0, float(weights[idx]))
        lines.append(math.sqrt(w) * l)
    if len(lines) < 2:
        return np.zeros(3, dtype=np.float64)
    A = np.vstack(lines)
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    v = vt[-1]
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    v = v / norm
    if abs(v[2]) < 1e-5:
        d = v[:2] / max(1e-12, float(np.linalg.norm(v[:2])))
        return np.array([d[0], d[1], 0.0], dtype=np.float64)
    if v[2] < 0.0:
        v = -v
    return np.array([v[0] / v[2], v[1] / v[2], 1.0], dtype=np.float64)


def _solve_intrinsics_orthocenter(
    finite_pts: np.ndarray,
) -> Optional[Tuple[np.ndarray, float]]:
    p0, p1, p2 = finite_pts[0], finite_pts[1], finite_pts[2]
    m = p1 - p2
    n = p0 - p2
    det = m[0] * n[1] - m[1] * n[0]
    if abs(det) < 1e-5:
        return None
    b = float(np.dot(p0, m))
    d = float(np.dot(p1, n))
    center = np.array(
        [(b * n[1] - m[1] * d) / det, (m[0] * d - b * n[0]) / det],
        dtype=np.float64,
    )
    f_sq = -float(np.dot(p0 - center, p1 - center))
    if not (f_sq > 1.0 and math.isfinite(f_sq)):
        return None
    return center, math.sqrt(f_sq)


def _project_so3_svd(R_tilde: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R_tilde)
    det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, det_sign])
    return U @ D @ Vt


def calibrate_from_vps(
    vps: Sequence[Sequence[float]],
    width: int,
    height: int,
    focal_prior: Optional[float] = None,
    principal_prior: Optional[Tuple[float, float]] = None,
    camera_id: str = "default",
) -> CameraCalibration:
    """Calibrate intrinsics (f, c) and SO(3) rotation from up to 3 orthogonal VPs."""
    res = make_default_calibration(width, height, camera_id)
    res.valid = False
    if width <= 0 or height <= 0:
        res.status = "Image dimensions are unavailable"
        return res

    pts = np.asarray(vps, dtype=np.float64)
    if pts.shape != (3, 3):
        res.status = "Expected 3x3 homogeneous vanishing points"
        return res

    present = [
        bool(np.all(np.isfinite(pts[i])) and np.linalg.norm(pts[i]) > 1e-7)
        for i in range(3)
    ]
    count = sum(present)
    if count < 2:
        res.status = "At least two independent vanishing directions are required"
        return res

    finite_pts = np.zeros((3, 2), dtype=np.float64)
    all_finite = True
    for i in range(3):
        if not present[i] or abs(pts[i, 2]) < 1e-7:
            all_finite = False
        else:
            finite_pts[i] = pts[i, :2] / pts[i, 2]

    has_f_prior = focal_prior is not None and focal_prior > 1.0 and math.isfinite(focal_prior)
    has_c_prior = (
        principal_prior is not None
        and math.isfinite(principal_prior[0])
        and math.isfinite(principal_prior[1])
    )

    center = (
        np.array(principal_prior, dtype=np.float64)
        if has_c_prior
        else np.array([width * 0.5, height * 0.5], dtype=np.float64)
    )
    focal = float(focal_prior) if has_f_prior else 0.0

    if all_finite and count == 3 and not has_c_prior and not has_f_prior:
        solved = _solve_intrinsics_orthocenter(finite_pts)
        if solved is None:
            res.status = "VP triangle is degenerate or implies invalid focal length"
            return res
        center, focal = solved
    elif not has_f_prior and all_finite and count == 3:
        f_sq_sum = 0.0
        n_c = 0
        for i in range(3):
            for j in range(i + 1, 3):
                sq = -float(np.dot(finite_pts[i] - center, finite_pts[j] - center))
                if sq > 1.0 and math.isfinite(sq):
                    f_sq_sum += sq
                    n_c += 1
        if n_c == 0:
            res.status = "Principal-point prior does not yield a valid focal length"
            return res
        focal = math.sqrt(f_sq_sum / n_c)
    elif not has_f_prior:
        res.status = "Underconstrained: provide focal_prior and principal_prior"
        return res

    directions = np.zeros((3, 3), dtype=np.float64)
    axes: List[int] = []
    for i in range(3):
        if not present[i]:
            continue
        pt = pts[i].copy()
        if pt[2] < 0.0:
            pt = -pt
        ray = np.array(
            [
                (pt[0] - center[0] * pt[2]) / focal,
                -(pt[1] - center[1] * pt[2]) / focal,
                -pt[2],
            ],
            dtype=np.float64,
        )
        rn = float(np.linalg.norm(ray))
        if not (rn > 1e-7 and math.isfinite(rn)):
            res.status = "Invalid ray from vanishing point"
            return res
        directions[i] = ray / rn
        axes.append(i)

    residual = 0.0
    for ii in range(len(axes)):
        for jj in range(ii + 1, len(axes)):
            residual = max(residual, abs(float(np.dot(directions[axes[ii]], directions[axes[jj]]))))
    if residual > 0.35:
        res.orthogonality_residual_before_ortho = residual
        res.orthogonality_residual_deg = math.degrees(math.asin(min(1.0, residual)))
        res.status = "VP directions are not orthogonal under the current intrinsics"
        return res

    if present[0] and present[1]:
        x = directions[0]
        y = directions[1] - x * float(np.dot(x, directions[1]))
        if np.linalg.norm(y) < 1e-5:
            res.status = "Degenerate X/Y vanishing directions"
            return res
        y = y / np.linalg.norm(y)
        z = np.cross(x, y)
        z = z / np.linalg.norm(z)
        if present[2] and float(np.dot(z, directions[2])) < 0.0:
            y = -y
            z = -z
    elif present[0] and present[2]:
        x = directions[0]
        z = directions[2] - x * float(np.dot(x, directions[2]))
        if np.linalg.norm(z) < 1e-5:
            res.status = "Degenerate X/Z vanishing directions"
            return res
        z = z / np.linalg.norm(z)
        y = np.cross(z, x)
        y = y / np.linalg.norm(y)
    else:
        y = directions[1]
        z = directions[2] - y * float(np.dot(y, directions[2]))
        if np.linalg.norm(z) < 1e-5:
            res.status = "Degenerate Y/Z vanishing directions"
            return res
        z = z / np.linalg.norm(z)
        x = np.cross(y, z)
        x = x / np.linalg.norm(x)

    R_gl = _project_so3_svd(np.column_stack([x, y, z]))
    frob_err = float(np.linalg.norm(R_gl.T @ R_gl - np.eye(3), ord="fro"))
    det_err = abs(float(np.linalg.det(R_gl)) - 1.0)
    used_prior = has_f_prior or has_c_prior or (not all_finite) or (count < 3)

    return CameraCalibration(
        fx=float(focal),
        fy=float(focal),
        cx=float(center[0]),
        cy=float(center[1]),
        width=int(width),
        height=int(height),
        R_gl=R_gl,
        source="vp_with_prior" if used_prior else "vp",
        camera_id=camera_id,
        valid=True,
        used_prior=used_prior,
        has_valid_intrinsics=True,
        has_valid_rotation=True,
        metric_scale_valid=False,
        orthogonality_residual_deg=math.degrees(math.asin(min(1.0, residual))),
        orthogonality_residual_before_ortho=residual,
        rotation_ortho_error_frob=frob_err,
        rotation_det_error=det_err,
        focal_uncertainty_px=focal * (0.05 if used_prior else 0.02),
        principal_uncertainty_px=10.0 if used_prior else 5.0,
        rotation_uncertainty_deg=max(0.1, math.degrees(math.asin(min(1.0, residual)))),
        status="Calibrated with priors" if used_prior else "Calibrated from 3 finite VPs",
    )


def auto_extract_manhattan_vps_lsd(
    image_bgr: np.ndarray,
    seed: int = 0,
    min_length_px: float = 20.0,
    ransac_iters: int = 120,
    inlier_thresh_px: float = 2.0,
) -> Tuple[Optional[np.ndarray], Dict[str, object]]:
    """Automatic LSD + sequential RANSAC 3-VP extractor for E1 baseline comparison."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = lsd.detect(gray)[0]
    if detected is None or len(detected) < 6:
        return None, {"num_segments": 0, "reason": "Insufficient LSD segments"}

    segs = detected.reshape(-1, 4)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = lengths >= min_length_px
    segs = segs[keep]
    lengths = lengths[keep]
    if len(segs) < 6:
        return None, {"num_segments": int(len(segs)), "reason": "Insufficient long LSD segments"}

    # Homogeneous line equations l = p1 x p2 and midpoints
    p1 = np.column_stack([segs[:, 0], segs[:, 1], np.ones(len(segs))])
    p2 = np.column_stack([segs[:, 2], segs[:, 3], np.ones(len(segs))])
    lines = np.cross(p1, p2)
    ab_norm = np.hypot(lines[:, 0], lines[:, 1])
    valid_l = ab_norm > 1e-8
    segs = segs[valid_l]
    lengths = lengths[valid_l]
    lines = lines[valid_l] / ab_norm[valid_l, None]
    mids = 0.5 * (segs[:, :2] + segs[:, 2:4])

    rng = np.random.default_rng(seed)
    remaining = np.arange(len(segs))
    vps = []
    cluster_counts = []

    for _ in range(3):
        if len(remaining) < 2:
            break
        best_inliers = None
        best_score = -1.0
        n_rem = len(remaining)
        for _it in range(ransac_iters):
            idx_pair = rng.choice(n_rem, size=2, replace=False)
            i1, i2 = remaining[idx_pair[0]], remaining[idx_pair[1]]
            vp = np.cross(lines[i1], lines[i2])
            vn = np.linalg.norm(vp)
            if vn < 1e-9:
                continue
            vp = vp / vn
            # Algebraic/perp residual from segment endpoints to ray through midpoint & vp
            if abs(vp[2]) > 1e-5:
                vp_xy = vp[:2] / vp[2]
                # Distance of endpoints to line joining midpoint and vp_xy
                dirs = vp_xy[None, :] - mids[remaining]
                dn = np.hypot(dirs[:, 0], dirs[:, 1]) + 1e-9
                dirs = dirs / dn[:, None]
                d1 = np.abs(
                    (segs[remaining, 0] - mids[remaining, 0]) * (-dirs[:, 1])
                    + (segs[remaining, 1] - mids[remaining, 1]) * dirs[:, 0]
                )
                d2 = np.abs(
                    (segs[remaining, 2] - mids[remaining, 0]) * (-dirs[:, 1])
                    + (segs[remaining, 3] - mids[remaining, 1]) * dirs[:, 0]
                )
                err = np.maximum(d1, d2)
            else:
                # Infinite VP direction (vp[0], vp[1]): angle difference with segment
                seg_dirs = segs[remaining, 2:4] - segs[remaining, :2]
                seg_dirs = seg_dirs / (np.linalg.norm(seg_dirs, axis=1, keepdims=True) + 1e-9)
                vp_dir = vp[:2] / (np.linalg.norm(vp[:2]) + 1e-9)
                sin_ang = np.abs(seg_dirs[:, 0] * vp_dir[1] - seg_dirs[:, 1] * vp_dir[0])
                err = 0.5 * lengths[remaining] * sin_ang
            inliers = remaining[err < inlier_thresh_px]
            score = float(lengths[inliers].sum())
            if score > best_score:
                best_score = score
                best_inliers = inliers
        if best_inliers is None or len(best_inliers) < 2:
            break
        inlier_segs = [
            [[float(segs[k, 0]), float(segs[k, 1])], [float(segs[k, 2]), float(segs[k, 3])]]
            for k in best_inliers
        ]
        vp_ref = estimate_vanishing_point_svd(inlier_segs, weights=lengths[best_inliers])
        if np.linalg.norm(vp_ref) < 1e-7:
            break
        vps.append(vp_ref)
        cluster_counts.append(int(len(best_inliers)))
        mask = np.isin(remaining, best_inliers, invert=True)
        remaining = remaining[mask]

    if len(vps) < 3:
        return None, {
            "num_segments": int(len(segs)),
            "clusters_found": len(vps),
            "reason": "Fewer than 3 vanishing point clusters",
        }
    return np.vstack(vps[:3]), {
        "num_segments": int(len(segs)),
        "cluster_counts": cluster_counts,
        "reason": "ok",
    }


def backproject_points(
    u: np.ndarray,
    v: np.ndarray,
    depth_z: np.ndarray,
    cal: CameraCalibration,
    to_opengl: bool = True,
) -> np.ndarray:
    y_term = (v - cal.cy) / max(1e-6, cal.fy)
    x_term = ((u - cal.cx) - cal.skew * y_term) / max(1e-6, cal.fx)
    Xc = x_term * depth_z
    Yc = y_term * depth_z
    Zc = depth_z
    if to_opengl:
        return np.stack([Xc, -Yc, -Zc], axis=-1)
    return np.stack([Xc, Yc, Zc], axis=-1)


def project_points_cv(pts_cv: np.ndarray, cal: CameraCalibration) -> np.ndarray:
    z = pts_cv[..., 2]
    yn = pts_cv[..., 1] / z
    xn = pts_cv[..., 0] / z
    u = cal.fx * xn + cal.skew * yn + cal.cx
    v = cal.fy * yn + cal.cy
    return np.stack([u, v], axis=-1)


# ---------- M1 & M4: Depth Proxy, Metric Fitting, Ground Plane ----------


@dataclass
class DepthCalibrationResult:
    model: str
    polarity: str
    scale: float
    shift: float
    valid: bool
    units: str = "m"
    min_raw_valid: float = 1e-4
    min_denominator: float = 1e-4
    max_depth_clip: float = 200.0
    condition_number: float = 1.0
    rmse_train: float = 0.0
    physical_ref_count: int = 0
    ground_ref_count: int = 0
    failure_reason: str = ""
    param_cov: Optional[np.ndarray] = None  # 2x2 parameter covariance for (a, b) or (s, 0)


def compute_depth_proxy(
    raw: np.ndarray,
    polarity: str = "inverse_depth",
    min_valid_raw: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Explicit depth-like proxy d from raw prediction r.

    - inverse_depth (DA-V2): larger r = closer; valid where finite & r > min_valid_raw, d = 1 / r.
    - direct_depth: larger r = farther; valid where finite & r > min_valid_raw, d = r.
    """
    arr = np.asarray(raw, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > min_valid_raw)
    proxy = np.zeros_like(arr, dtype=np.float64)
    if polarity == "inverse_depth":
        proxy[valid] = 1.0 / arr[valid]
    elif polarity == "direct_depth":
        proxy[valid] = arr[valid]
    else:
        raise ValueError(f"Unknown polarity: {polarity}")
    return proxy, valid


def _solve_conditioned_2x2(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> Tuple[bool, float, float, float, str, Optional[np.ndarray]]:
    if len(x) < 2:
        return False, 0.0, 0.0, 1.0, "At least two valid reference points required", None
    w = np.asarray(w, dtype=np.float64)
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0.0)
    x, y, w = x[good], y[good], w[good]
    if len(x) < 2:
        return False, 0.0, 0.0, 1.0, "Insufficient finite positive-weight references", None
    sum_w = float(np.sum(w))
    if sum_w <= 1e-12:
        return False, 0.0, 0.0, 1.0, "Total weight is zero", None
    mean_x = float(np.sum(w * x) / sum_w)
    mean_y = float(np.sum(w * y) / sum_w)
    dx = x - mean_x
    dy = y - mean_y
    var_x = float(np.sum(w * dx * dx))
    sigma_x = math.sqrt(var_x / sum_w)
    if not (sigma_x > 1e-7 and math.isfinite(sigma_x)):
        return False, 0.0, 0.0, 1e9, "Rank-deficient references: constant or near-constant predictions", None
    a = float(np.sum(w * dx * dy) / var_x)
    b = mean_y - a * mean_x
    if not (math.isfinite(a) and math.isfinite(b)):
        return False, 0.0, 0.0, 1e9, "Non-finite fit parameters", None
    cond = max(1.0, max(sigma_x, 1.0 / sigma_x))
    if cond > 1e8:
        return False, 0.0, 0.0, cond, "Ill-conditioned design matrix", None

    # Parameter covariance (A^T W A)^-1 * s^2
    cov = None
    if len(x) > 2:
        res = a * x + b - y
        dof = max(1, len(x) - 2)
        s2 = float(np.sum(w * res * res) / dof)
        A = np.column_stack([x, np.ones_like(x)])
        AtWA = (A * w[:, None]).T @ A
        try:
            cov = s2 * np.linalg.inv(AtWA)
        except np.linalg.LinAlgError:
            cov = None
    return True, a, b, cond, "", cov


def fit_scale_only(
    raw_vals: Sequence[float],
    z_vals: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    polarity: str = "inverse_depth",
    min_valid_raw: float = 1e-4,
) -> DepthCalibrationResult:
    r = np.asarray(raw_vals, dtype=np.float64)
    z = np.asarray(z_vals, dtype=np.float64)
    w = np.ones_like(z) if weights is None else np.asarray(weights, dtype=np.float64)
    d, d_valid = compute_depth_proxy(r, polarity=polarity, min_valid_raw=min_valid_raw)
    good = d_valid & np.isfinite(z) & (z > 0.0) & np.isfinite(w) & (w > 0.0)
    if not np.any(good):
        return DepthCalibrationResult(
            model="scale_only",
            polarity=polarity,
            scale=1.0,
            shift=0.0,
            valid=False,
            min_raw_valid=min_valid_raw,
            failure_reason="No valid positive reference observations",
        )
    d_g, z_g, w_g = d[good], z[good], w[good]
    den = float(np.sum(w_g * d_g * d_g))
    num = float(np.sum(w_g * d_g * z_g))
    if not (den > 1e-12 and math.isfinite(den) and math.isfinite(num)):
        return DepthCalibrationResult(
            model="scale_only",
            polarity=polarity,
            scale=1.0,
            shift=0.0,
            valid=False,
            min_raw_valid=min_valid_raw,
            failure_reason="Zero or non-finite normal-equation denominator",
        )
    s = num / den
    if not (s > 0.0 and math.isfinite(s)):
        return DepthCalibrationResult(
            model="scale_only",
            polarity=polarity,
            scale=1.0,
            shift=0.0,
            valid=False,
            min_raw_valid=min_valid_raw,
            failure_reason="Non-positive estimated scale",
        )
    rmse = math.sqrt(float(np.sum(w_g * (s * d_g - z_g) ** 2) / np.sum(w_g)))
    cov = None
    if len(d_g) > 1:
        s2 = float(np.sum(w_g * (s * d_g - z_g) ** 2) / max(1, len(d_g) - 1))
        cov = np.array([[s2 / den, 0.0], [0.0, 0.0]], dtype=np.float64)
    return DepthCalibrationResult(
        model="scale_only",
        polarity=polarity,
        scale=s,
        shift=0.0,
        valid=True,
        min_raw_valid=min_valid_raw,
        rmse_train=rmse,
        physical_ref_count=int(np.sum(good)),
        param_cov=cov,
    )


def fit_affine(
    raw_vals: Sequence[float],
    z_vals: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    polarity: str = "inverse_depth",
    min_valid_raw: float = 1e-4,
) -> DepthCalibrationResult:
    r = np.asarray(raw_vals, dtype=np.float64)
    z = np.asarray(z_vals, dtype=np.float64)
    w = np.ones_like(z) if weights is None else np.asarray(weights, dtype=np.float64)
    d, d_valid = compute_depth_proxy(r, polarity=polarity, min_valid_raw=min_valid_raw)
    good = d_valid & np.isfinite(z) & (z > 0.0) & np.isfinite(w) & (w > 0.0)
    d_g, z_g, w_g = d[good], z[good], w[good]
    ok, a, b, cond, reason, cov = _solve_conditioned_2x2(d_g, z_g, w_g)
    if not ok:
        return DepthCalibrationResult(
            model="affine",
            polarity=polarity,
            scale=1.0,
            shift=0.0,
            valid=False,
            min_raw_valid=min_valid_raw,
            condition_number=cond,
            failure_reason=reason,
        )
    if not (a > 0.0):
        return DepthCalibrationResult(
            model="affine",
            polarity=polarity,
            scale=a,
            shift=b,
            valid=False,
            min_raw_valid=min_valid_raw,
            condition_number=cond,
            failure_reason="Affine slope must be positive on depth proxy",
        )
    if np.any(a * d_g + b <= 0.0):
        return DepthCalibrationResult(
            model="affine",
            polarity=polarity,
            scale=a,
            shift=b,
            valid=False,
            min_raw_valid=min_valid_raw,
            condition_number=cond,
            failure_reason="Affine fit produces non-positive depths on references",
        )
    rmse = math.sqrt(float(np.sum(w_g * (a * d_g + b - z_g) ** 2) / np.sum(w_g)))
    return DepthCalibrationResult(
        model="affine",
        polarity=polarity,
        scale=a,
        shift=b,
        valid=True,
        min_raw_valid=min_valid_raw,
        condition_number=cond,
        rmse_train=rmse,
        physical_ref_count=int(len(d_g)),
        param_cov=cov,
    )


def fit_inverse_depth(
    raw_vals: Sequence[float],
    z_vals: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    min_denominator: float = 1e-4,
    refine_metric: bool = False,
) -> DepthCalibrationResult:
    r = np.asarray(raw_vals, dtype=np.float64)
    z = np.asarray(z_vals, dtype=np.float64)
    w = np.ones_like(z) if weights is None else np.asarray(weights, dtype=np.float64)
    good = np.isfinite(r) & np.isfinite(z) & (z > 1e-5) & np.isfinite(w) & (w > 0.0)
    r_g, z_g, w_g = r[good], z[good], w[good]
    ok, a, b, cond, reason, cov = _solve_conditioned_2x2(r_g, 1.0 / z_g, w_g)
    if not ok:
        return DepthCalibrationResult(
            model="inverse_depth",
            polarity="inverse_depth",
            scale=1.0,
            shift=0.0,
            valid=False,
            min_denominator=min_denominator,
            condition_number=cond,
            failure_reason=reason,
        )
    if not (a > 0.0):
        return DepthCalibrationResult(
            model="inverse_depth",
            polarity="inverse_depth",
            scale=a,
            shift=b,
            valid=False,
            min_denominator=min_denominator,
            condition_number=cond,
            failure_reason="Inverse-depth slope must be positive",
        )
    if np.any(a * r_g + b <= min_denominator):
        return DepthCalibrationResult(
            model="inverse_depth",
            polarity="inverse_depth",
            scale=a,
            shift=b,
            valid=False,
            min_denominator=min_denominator,
            condition_number=cond,
            failure_reason="Inverse-depth denominator is non-positive on references",
        )

    if refine_metric and len(r_g) >= 2:
        # Gauss-Newton refinement directly in metric depth space (Paper Eq. 186)
        cur_a, cur_b = a, b
        for _ in range(8):
            den = cur_a * r_g + cur_b
            if np.any(den <= min_denominator):
                break
            pred = 1.0 / den
            res_m = pred - z_g
            J = np.column_stack([-r_g / (den * den), -1.0 / (den * den)])
            JtWJ = (J * w_g[:, None]).T @ J + 1e-9 * np.eye(2)
            step = -np.linalg.solve(JtWJ, (J * w_g[:, None]).T @ res_m)
            cand_a, cand_b = cur_a + float(step[0]), cur_b + float(step[1])
            if cand_a > 0.0 and np.all(cand_a * r_g + cand_b > min_denominator):
                cand_err = float(np.sum(w_g * (1.0 / (cand_a * r_g + cand_b) - z_g) ** 2))
                cur_err = float(np.sum(w_g * res_m ** 2))
                if cand_err <= cur_err:
                    cur_a, cur_b = cand_a, cand_b
                    if np.linalg.norm(step) < 1e-7:
                        break
        a, b = cur_a, cur_b

    pred_z = 1.0 / (a * r_g + b)
    rmse = math.sqrt(float(np.sum(w_g * (pred_z - z_g) ** 2) / np.sum(w_g)))
    return DepthCalibrationResult(
        model="inverse_depth",
        polarity="inverse_depth",
        scale=a,
        shift=b,
        valid=True,
        min_denominator=min_denominator,
        condition_number=cond,
        rmse_train=rmse,
        physical_ref_count=int(len(r_g)),
        param_cov=cov,
    )


def evaluate_depth_fit(
    raw_map: np.ndarray, fit: DepthCalibrationResult
) -> Tuple[np.ndarray, np.ndarray]:
    if not fit.valid:
        raise ValueError(f"Cannot evaluate invalid fit: {fit.failure_reason}")
    r = np.asarray(raw_map, dtype=np.float64)
    if fit.model in ("inverse_depth", "ground_plane_inverse_depth"):
        denom = fit.scale * r + fit.shift
        valid = np.isfinite(r) & (denom > fit.min_denominator)
        z = np.zeros_like(r, dtype=np.float64)
        z[valid] = np.minimum(1.0 / denom[valid], fit.max_depth_clip)
        valid = valid & (z > 0.0) & np.isfinite(z)
        return z, valid
    d, d_valid = compute_depth_proxy(r, polarity=fit.polarity, min_valid_raw=fit.min_raw_valid)
    z = fit.scale * d + fit.shift
    valid = d_valid & np.isfinite(z) & (z > 0.0)
    z = np.where(valid, np.minimum(z, fit.max_depth_clip), 0.0)
    return z, valid


def intersect_ground_plane(
    u: np.ndarray,
    v: np.ndarray,
    cal: CameraCalibration,
    normal_cv: np.ndarray,
    d0: float,
    min_ray_dot: float = 0.05,
    max_depth_m: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ray-plane intersection Z = -d0 / (n^T q) in CV coordinates."""
    n = np.asarray(normal_cv, dtype=np.float64)
    nn = float(np.linalg.norm(n))
    if nn < 1e-8 or not math.isfinite(d0):
        return np.zeros_like(u, dtype=np.float64), np.zeros_like(u, dtype=bool)
    n = n / nn
    d0_n = float(d0) / nn
    rays = backproject_points(
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
        np.ones_like(u, dtype=np.float64),
        cal,
        to_opengl=False,
    )
    ray_norms = np.linalg.norm(rays, axis=-1)
    denom = rays @ n
    cos_ang = np.abs(denom) / np.maximum(ray_norms, 1e-9)
    valid_ray = (cos_ang >= min_ray_dot) & np.isfinite(denom)
    z = np.zeros_like(denom, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        z[valid_ray] = -d0_n / denom[valid_ray]
    valid = valid_ray & np.isfinite(z) & (z > 0.05) & (z <= max_depth_m)
    return np.where(valid, z, 0.0), valid


def fit_ground_plane_assisted(
    phys_raw: Sequence[float],
    phys_z: Sequence[float],
    phys_weights: Optional[Sequence[float]],
    ground_uv: Optional[np.ndarray],
    ground_raw: Optional[Sequence[float]],
    cal: CameraCalibration,
    normal_cv: Optional[np.ndarray],
    d0: Optional[float],
    target_model: str = "ground_plane_inverse_depth",
    plane_weight: float = 0.5,
    huber_delta: float = 0.25,
    min_ray_dot: float = 0.05,
    max_depth_m: float = 80.0,
) -> DepthCalibrationResult:
    p_r = np.asarray(phys_raw, dtype=np.float64)
    p_z = np.asarray(phys_z, dtype=np.float64)
    p_w = np.ones_like(p_z) if phys_weights is None else np.asarray(phys_weights, dtype=np.float64)
    p_good = np.isfinite(p_r) & np.isfinite(p_z) & (p_z > 0.0) & (p_w > 0.0)

    r_list = [p_r[p_good]]
    z_list = [p_z[p_good]]
    w_list = [p_w[p_good]]
    n_phys = int(np.sum(p_good))
    n_ground = 0

    if (
        ground_uv is not None
        and ground_raw is not None
        and normal_cv is not None
        and d0 is not None
        and plane_weight > 0.0
        and len(ground_uv) > 0
    ):
        g_uv = np.asarray(ground_uv, dtype=np.float64)
        g_r = np.asarray(ground_raw, dtype=np.float64)
        g_z, g_ok = intersect_ground_plane(
            g_uv[:, 0], g_uv[:, 1], cal, normal_cv, d0,
            min_ray_dot=min_ray_dot, max_depth_m=max_depth_m,
        )
        g_ok = g_ok & np.isfinite(g_r)
        n_ground = int(np.sum(g_ok))
        if n_ground > 0:
            r_list.append(g_r[g_ok])
            z_list.append(g_z[g_ok])
            w_list.append(np.full(n_ground, float(plane_weight), dtype=np.float64))

    all_r = np.concatenate(r_list) if r_list else np.array([], dtype=np.float64)
    all_z = np.concatenate(z_list) if z_list else np.array([], dtype=np.float64)
    all_w = np.concatenate(w_list) if w_list else np.array([], dtype=np.float64)

    if len(all_r) == 0:
        return DepthCalibrationResult(
            model=target_model,
            polarity="inverse_depth",
            scale=1.0,
            shift=0.0,
            valid=False,
            failure_reason="No valid physical references or ground-plane rays",
        )

    def _run_fit(weights_vec: np.ndarray) -> DepthCalibrationResult:
        if target_model in ("ground_plane_scale", "scale_only"):
            f = fit_scale_only(all_r, all_z, weights_vec, polarity="inverse_depth")
            f.model = "ground_plane_scale"
            return f
        f = fit_inverse_depth(all_r, all_z, weights_vec)
        f.model = "ground_plane_inverse_depth"
        return f

    fit = _run_fit(all_w)
    if not fit.valid:
        return fit

    # 4-step Huber IRLS
    for _ in range(4):
        pred, ok = evaluate_depth_fit(all_r, fit)
        if not np.all(ok):
            break
        abs_err = np.abs(pred - all_z)
        robust = np.where(abs_err <= huber_delta, 1.0, huber_delta / np.maximum(abs_err, 1e-6))
        updated = _run_fit(all_w * robust)
        if not updated.valid:
            break
        fit = updated

    fit.physical_ref_count = n_phys
    fit.ground_ref_count = n_ground
    return fit


def semantic_regularize_depth(
    depth_map: np.ndarray,
    image_rgb: np.ndarray,
    seg_labels: Optional[np.ndarray],
    alpha: float = 0.015,
    beta: float = 4.0,
    step_size: float = 0.15,
    iterations: int = 5,
) -> np.ndarray:
    """Class- and appearance-aware edge-preserving regularization (Paper Eq. 291-292).

    Minimizes sum w_ij |D_i - D_j| via weighted Jacobi diffusion while preventing
    smoothing across semantic boundaries (S_i != S_j) and strong intensity edges.
    """
    D = np.asarray(depth_map, dtype=np.float64).copy()
    I = np.asarray(image_rgb, dtype=np.float64)
    if I.max() > 1.5:
        I = I / 255.0
    S = np.asarray(seg_labels) if seg_labels is not None else None

    for _ in range(iterations):
        acc = np.zeros_like(D)
        w_sum = np.zeros_like(D)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y0, y1 = max(0, -dy), D.shape[0] - max(0, dy)
            x0, x1 = max(0, -dx), D.shape[1] - max(0, dx)
            ny0, ny1 = y0 + dy, y1 + dy
            nx0, nx1 = x0 + dx, x1 + dx
            color_diff = np.linalg.norm(I[y0:y1, x0:x1] - I[ny0:ny1, nx0:nx1], axis=-1)
            sem_diff = (
                (S[y0:y1, x0:x1] != S[ny0:ny1, nx0:nx1]).astype(np.float64)
                if S is not None
                else 0.0
            )
            w = np.exp(-alpha * (color_diff * 255.0) - beta * sem_diff)
            acc[y0:y1, x0:x1] += w * D[ny0:ny1, nx0:nx1]
            w_sum[y0:y1, x0:x1] += w
        D = (1.0 - step_size) * D + step_size * (acc / np.maximum(w_sum, 1e-6))
    return D


def propagate_depth_and_3d_uncertainty(
    raw_map: np.ndarray,
    fit: DepthCalibrationResult,
    cal: CameraCalibration,
    sigma_raw: float = 0.03,
    sigma_u: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order analytical uncertainty propagation (Paper Eq. 296-305, A8/R5).

    Returns (depth_m, sigma_depth_m, scalar_3d_uncertainty_U).
    """
    z_m, valid = evaluate_depth_fit(raw_map, fit)
    r = np.asarray(raw_map, dtype=np.float64)
    if fit.param_cov is not None:
        var_a = max(0.0, float(fit.param_cov[0, 0]))
        var_b = max(0.0, float(fit.param_cov[1, 1]))
        cov_ab = float(fit.param_cov[0, 1])
    else:
        var_a = (0.05 * fit.scale) ** 2
        var_b = (0.05 * max(abs(fit.shift), 0.1)) ** 2
        cov_ab = 0.0

    if fit.model in ("inverse_depth", "ground_plane_inverse_depth"):
        denom = np.where(valid, fit.scale * r + fit.shift, 1.0)
        d_dm_da = -r / (denom * denom)
        d_dm_db = -1.0 / (denom * denom)
        d_dm_dr = -fit.scale / (denom * denom)
    else:
        d, _ = compute_depth_proxy(r, polarity=fit.polarity, min_valid_raw=fit.min_raw_valid)
        d_dm_da = d
        d_dm_db = np.ones_like(d)
        if fit.polarity == "inverse_depth":
            d_dm_dr = -fit.scale / np.maximum(r * r, 1e-8)
        else:
            d_dm_dr = np.full_like(r, fit.scale)

    var_z = (
        (d_dm_da ** 2) * var_a
        + (d_dm_db ** 2) * var_b
        + 2.0 * d_dm_da * d_dm_db * cov_ab
        + (d_dm_dr ** 2) * (sigma_raw ** 2)
    )
    var_z = np.where(valid, np.maximum(var_z, 1e-8), 0.0)
    sigma_z = np.sqrt(var_z)

    # Scalar 3D uncertainty U = sqrt(tr(Sigma_P)) using Eq. 296-306
    H, W = r.shape[:2]
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xn = (uu - cal.cx) / max(1.0, cal.fx)
    yn = (vv - cal.cy) / max(1.0, cal.fy)
    var_f = cal.focal_uncertainty_px ** 2
    var_c = cal.principal_uncertainty_px ** 2
    var_x = (
        (xn ** 2) * var_z
        + ((xn * z_m / max(1.0, cal.fx)) ** 2) * var_f
        + ((z_m / max(1.0, cal.fx)) ** 2) * (var_c + sigma_u ** 2)
    )
    var_y = (
        (yn ** 2) * var_z
        + ((yn * z_m / max(1.0, cal.fy)) ** 2) * var_f
        + ((z_m / max(1.0, cal.fy)) ** 2) * (var_c + sigma_u ** 2)
    )
    U = np.sqrt(np.where(valid, var_x + var_y + var_z, 0.0))
    return z_m, sigma_z, U


# ---------- M3: Display Normalization & Temporal Smoothing ----------


class DepthDisplayNormalizer:
    """Separates display normalization from numerical float32 depth (M3)."""

    def __init__(
        self,
        mode: str = "legacy_percentile",
        fixed_low: float = 0.0,
        fixed_high: float = 10.0,
        ema_alpha: float = 0.25,
    ) -> None:
        self.mode = mode
        self.fixed_low = float(fixed_low)
        self.fixed_high = max(self.fixed_low + 1e-4, float(fixed_high))
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self._ema_low: Optional[float] = None
        self._ema_high: Optional[float] = None
        self._ema_frame: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._ema_low = None
        self._ema_high = None
        self._ema_frame = None

    def smooth_raw(self, raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float32)
        if self.mode != "smoothed":
            return arr
        if self._ema_frame is None or self._ema_frame.shape != arr.shape:
            self._ema_frame = arr.copy()
            return self._ema_frame
        finite = np.isfinite(arr)
        self._ema_frame[finite] = (
            self.ema_alpha * arr[finite] + (1.0 - self.ema_alpha) * self._ema_frame[finite]
        )
        return self._ema_frame.copy()

    def to_uint8(
        self, raw: np.ndarray, invert: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        values = np.asarray(raw, dtype=np.float32)
        finite = np.isfinite(values)
        if not finite.any():
            return np.full(values.shape, 127, dtype=np.uint8), 0.0, 1.0

        if self.mode == "fixed_reference":
            low, high = self.fixed_low, self.fixed_high
        elif self.mode == "raw":
            low = float(np.min(values[finite]))
            high = float(np.max(values[finite]))
        else:
            low, high = np.percentile(values[finite], (2.0, 98.0))
            low, high = float(low), float(high)
            if self.mode == "smoothed":
                if self._ema_low is None or self._ema_high is None:
                    self._ema_low, self._ema_high = low, high
                else:
                    self._ema_low = self.ema_alpha * low + (1.0 - self.ema_alpha) * self._ema_low
                    self._ema_high = self.ema_alpha * high + (1.0 - self.ema_alpha) * self._ema_high
                low, high = self._ema_low, self._ema_high

        if high - low < 1e-6:
            return np.full(values.shape, 127, dtype=np.uint8), low, high
        norm = np.clip((values - low) / (high - low), 0.0, 1.0)
        if invert:
            norm = 1.0 - norm
        norm[~finite] = 0.5
        return np.round(norm * 255.0).astype(np.uint8), low, high
