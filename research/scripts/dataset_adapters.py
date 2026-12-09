"""Dataset adapters for TerraVue Gate 2 evaluation (synthetic rendered rooms +
official public dataset adapters for York Urban DB, NYU-VP, NYU Depth V2,
KITTI, DIODE, ETH3D, and iBims-1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import pathlib

import cv2
import numpy as np


@dataclass
class SyntheticScene:
    scene_id: str
    rgb: np.ndarray            # HxWx3 uint8 (RGB)
    bgr: np.ndarray            # HxWx3 uint8 (BGR)
    depth_m: np.ndarray        # HxW float64 optical-axis Z in metres
    valid_mask: np.ndarray     # HxW bool
    ground_mask: np.ndarray    # HxW bool (floor pixels)
    seg_mask: np.ndarray       # HxW int32 (0=floor,1=left/right wall,2=back wall,3=ceiling,4=box)
    K: np.ndarray              # 3x3 float64
    R_cv: np.ndarray           # 3x3 float64 (world -> camera CV)
    t_cv: np.ndarray           # 3, float64
    plane_normal_cv: np.ndarray
    plane_d0: float
    camera_height_m: float
    vps_gt: np.ndarray         # 3x3 homogeneous [u,v,w]
    segments_gt_by_axis: List[List[List[List[float]]]]  # 3 axes -> list of [[x1,y1],[x2,y2]]
    is_manhattan: bool = True


def _rot_cv_from_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def generate_synthetic_manhattan_scene(
    scene_id: str,
    width: int = 320,
    height: int = 240,
    fx: float = 280.0,
    fy: float = 280.0,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    yaw_deg: float = 12.0,
    pitch_deg: float = -8.0,
    roll_deg: float = 3.0,
    camera_height_m: float = 1.4,
    room_half_w: float = 2.6,
    room_height: float = 3.0,
    room_depth: float = 9.0,
    seed: int = 0,
    include_boxes: bool = True,
) -> SyntheticScene:
    """Analytically ray-casts a textured 3D Manhattan room with exact K, R, Z,
    ground plane, semantic labels, and 2D line segments along the 3 world axes.
    """
    rng = np.random.default_rng(seed)
    cx = width * 0.5 if cx is None else cx
    cy = height * 0.5 if cy is None else cy
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)

    # World frame: X right, Y up, Z forward; camera at C_w = [0, camera_height_m, 0]
    # CV frame: X right, Y down, Z forward -> baseline R_world_to_cv0 = diag(1, -1, 1)
    R_cam = _rot_cv_from_ypr(yaw_deg, pitch_deg, roll_deg)
    # Right-handed world -> CV camera matrix in SO(3) (det = +1)
    R_cv = R_cam @ np.diag([-1.0, -1.0, 1.0])
    C_w = np.array([0.0, camera_height_m, 0.0], dtype=np.float64)
    t_cv = -R_cv @ C_w

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pix = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
    rays_cv = pix @ K_inv.T
    rays_w = rays_cv @ R_cv  # since R_w_from_cv = R_cv.T

    # Intersect all rays with room planes:
    # Floor Y_w=0, Ceiling Y_w=room_height, Left X_w=-room_half_w, Right X_w=+room_half_w, Back Z_w=room_depth
    t_best = np.full((height, width), 1e9, dtype=np.float64)
    seg = np.full((height, width), 2, dtype=np.int32)
    hit_w = np.zeros((height, width, 3), dtype=np.float64)

    planes_w = [
        (0, np.array([0.0, 1.0, 0.0]), 0.0),                 # floor
        (3, np.array([0.0, -1.0, 0.0]), room_height),        # ceiling
        (1, np.array([1.0, 0.0, 0.0]), room_half_w),         # left wall X = -hw
        (1, np.array([-1.0, 0.0, 0.0]), room_half_w),        # right wall X = +hw
        (2, np.array([0.0, 0.0, -1.0]), room_depth),         # back wall Z = room_depth
    ]
    for label, nw, d_w in planes_w:
        denom = rays_w @ nw
        valid = denom < -1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -(float(np.dot(nw, C_w)) + d_w) / np.where(valid, denom, 1.0)
        mask = valid & (t > 0.2) & (t < t_best)
        t_best = np.where(mask, t, t_best)
        seg = np.where(mask, label, seg)

    # Optional foreground axis-aligned boxes for rich multi-depth occlusion
    if include_boxes:
        boxes = [
            ((-1.1, 0.0, 3.2), (-0.2, 1.1, 4.1)),
            ((0.4, 0.0, 4.8), (1.4, 1.6, 5.8)),
        ]
        for bmin, bmax in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_d = np.where(np.abs(rays_w) > 1e-8, 1.0 / rays_w, 1e12)
            t1 = (np.array(bmin) - C_w) * inv_d
            t2 = (np.array(bmax) - C_w) * inv_d
            tmin = np.max(np.minimum(t1, t2), axis=-1)
            tmax = np.min(np.maximum(t1, t2), axis=-1)
            hit_box = (tmax > np.maximum(tmin, 0.2)) & (tmin < t_best)
            t_best = np.where(hit_box, tmin, t_best)
            seg = np.where(hit_box, 4, seg)

    hit_w = C_w + t_best[..., None] * rays_w
    depth_m = t_best  # Since rays_cv[..., 2] == 1.0, Z_cv == t_best!

    # Textured shading for realistic appearance (floor tiles, wall bricks/stripes, box shading)
    rgb = np.zeros((height, width, 3), dtype=np.float64)
    tile_x = np.floor(hit_w[..., 0] * 2.0).astype(np.int32)
    tile_z = np.floor(hit_w[..., 2] * 2.0).astype(np.int32)
    checker = ((tile_x + tile_z) & 1).astype(np.float64)
    floor_col = np.stack(
        [150 + 45 * checker, 140 + 40 * checker, 125 + 35 * checker], axis=-1
    )
    wall_stripe = 0.85 + 0.15 * np.sin(hit_w[..., 2] * 3.0 + hit_w[..., 1] * 2.0)
    wall_col = np.stack([185 * wall_stripe, 175 * wall_stripe, 165 * wall_stripe], axis=-1)
    back_grid = (
        ((np.floor(hit_w[..., 0] * 1.5).astype(np.int32) + np.floor(hit_w[..., 1] * 1.5).astype(np.int32)) & 1)
    ).astype(np.float64)
    back_col = np.stack([140 + 30 * back_grid, 160 + 25 * back_grid, 185 + 20 * back_grid], axis=-1)
    ceil_col = np.full_like(rgb, 215.0)
    box_col = np.stack(
        [
            195 + 25 * np.sin(hit_w[..., 0] * 8.0),
            110 + 25 * np.cos(hit_w[..., 1] * 8.0),
            85 + 20 * np.sin(hit_w[..., 2] * 8.0),
        ],
        axis=-1,
    )

    rgb = np.where((seg == 0)[..., None], floor_col, rgb)
    rgb = np.where((seg == 1)[..., None], wall_col, rgb)
    rgb = np.where((seg == 2)[..., None], back_col, rgb)
    rgb = np.where((seg == 3)[..., None], ceil_col, rgb)
    rgb = np.where((seg == 4)[..., None], box_col, rgb)

    # Distance fog + subtle sensor noise
    att = np.clip(1.15 - 0.045 * depth_m, 0.55, 1.05)[..., None]
    rgb = np.clip(rgb * att + rng.normal(0.0, 2.0, size=rgb.shape), 0.0, 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Ground plane in CV coordinates: Y_w = 0 => normal_w = (0,1,0), d_w = 0
    # X_w = R_cv^T (X_cv - t_cv) => n_cv = R_cv @ [0,1,0]^T, d0 = -n_cv^T t_cv
    nw_floor = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    n_cv_floor = R_cv @ nw_floor
    # Flip so n_cv points downward (+Y_cv) for upright camera
    if n_cv_floor[1] < 0.0:
        n_cv_floor = -n_cv_floor
    d0_cv = -float(n_cv_floor @ t_cv)

    # Ground-truth VPs for world X, Y, Z axes
    vps_gt = np.zeros((3, 3), dtype=np.float64)
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1.0
        v = K @ (R_cv @ e)
        if abs(v[2]) < 1e-6:
            d = v[:2] / max(1e-12, float(np.linalg.norm(v[:2])))
            vps_gt[axis] = [d[0], d[1], 0.0]
        else:
            vps_gt[axis] = [v[0] / v[2], v[1] / v[2], 1.0]

    # Exact projected 3D segments along the 3 Manhattan axes
    segs_by_axis: List[List[List[List[float]]]] = [[], [], []]
    segments_3d = [
        # X-axis segments (floor/ceiling edges)
        (0, (-room_half_w, 0.0, 2.0), (room_half_w, 0.0, 2.0)),
        (0, (-room_half_w, 0.0, 5.0), (room_half_w, 0.0, 5.0)),
        (0, (-room_half_w, room_height, 3.0), (room_half_w, room_height, 3.0)),
        (0, (-room_half_w, room_height, 7.0), (room_half_w, room_height, 7.0)),
        # Y-axis verticals
        (1, (-room_half_w, 0.0, 4.0), (-room_half_w, room_height, 4.0)),
        (1, (room_half_w, 0.0, 4.0), (room_half_w, room_height, 4.0)),
        (1, (-room_half_w, 0.0, 8.5), (-room_half_w, room_height, 8.5)),
        (1, (room_half_w, 0.0, 8.5), (room_half_w, room_height, 8.5)),
        # Z-axis depth lines
        (2, (-room_half_w, 0.0, 1.5), (-room_half_w, 0.0, room_depth)),
        (2, (room_half_w, 0.0, 1.5), (room_half_w, 0.0, room_depth)),
        (2, (-room_half_w, room_height, 1.5), (-room_half_w, room_height, room_depth)),
        (2, (room_half_w, room_height, 1.5), (room_half_w, room_height, room_depth)),
    ]
    for ax, p1w, p2w in segments_3d:
        c1 = R_cv @ np.array(p1w) + t_cv
        c2 = R_cv @ np.array(p2w) + t_cv
        if c1[2] > 0.2 and c2[2] > 0.2:
            q1 = K @ c1
            q2 = K @ c2
            segs_by_axis[ax].append([[float(q1[0] / q1[2]), float(q1[1] / q1[2])], [float(q2[0] / q2[2]), float(q2[1] / q2[2])]])

    valid_mask = np.isfinite(depth_m) & (depth_m > 0.2) & (depth_m < 50.0)
    ground_mask = valid_mask & (seg == 0)
    return SyntheticScene(
        scene_id=scene_id,
        rgb=rgb,
        bgr=bgr,
        depth_m=depth_m,
        valid_mask=valid_mask,
        ground_mask=ground_mask,
        seg_mask=seg,
        K=K,
        R_cv=R_cv,
        t_cv=t_cv,
        plane_normal_cv=n_cv_floor,
        plane_d0=d0_cv,
        camera_height_m=camera_height_m,
        vps_gt=vps_gt,
        segments_gt_by_axis=segs_by_axis,
        is_manhattan=True,
    )


def generate_synthetic_suite(n_scenes: int = 12, width: int = 320, height: int = 240, seed: int = 42) -> List[SyntheticScene]:
    rng = np.random.default_rng(seed)
    scenes = []
    for i in range(n_scenes):
        fx = float(rng.uniform(230.0, 360.0))
        yaw = float(rng.uniform(-16.0, 16.0))
        pitch = float(rng.uniform(-12.0, -3.0))
        roll = float(rng.uniform(-6.0, 6.0))
        cam_h = float(rng.uniform(1.1, 1.8))
        scenes.append(
            generate_synthetic_manhattan_scene(
                scene_id=f"synth_room_{i:02d}",
                width=width,
                height=height,
                fx=fx,
                fy=fx,
                cx=width * 0.5 + float(rng.uniform(-12.0, 12.0)),
                cy=height * 0.5 + float(rng.uniform(-10.0, 10.0)),
                yaw_deg=yaw,
                pitch_deg=pitch,
                roll_deg=roll,
                camera_height_m=cam_h,
                room_half_w=float(rng.uniform(2.2, 3.4)),
                room_height=float(rng.uniform(2.6, 3.6)),
                room_depth=float(rng.uniform(7.5, 11.5)),
                seed=seed + i,
            )
        )
    return scenes


class ExternalDatasetStatus:
    """Checks availability of external datasets (York Urban, NYU-VP, NYU Depth V2,
    KITTI, DIODE, ETH3D, iBims-1) without fabricating missing ground truth.
    """

    SPECS = {
        "york_urban": {
            "env_var": "TERRAVUE_YORK_URBAN_DIR",
            "expected": "YorkUrbanDB images + Manhattan_Image_Line_Segments / GroundTruthVP_Orthogonal_CamParams.mat",
            "split": "Official 102-image benchmark",
        },
        "nyu_vp": {
            "env_var": "TERRAVUE_NYU_VP_DIR",
            "expected": "NYU-VP images + ground truth VP / rotation annotations",
            "split": "Official test split",
        },
        "nyu_depth_v2": {
            "env_var": "TERRAVUE_NYU_DEPTH_V2_DIR",
            "expected": "NYU Depth V2 official 654 test split (Eigen crop [45:471, 41:601], depth (0, 10] m)",
            "split": "Eigen 654 test",
        },
        "kitti": {
            "env_var": "TERRAVUE_KITTI_DIR",
            "expected": "KITTI Eigen 697 test split (Garg crop, depth (0, 80] m)",
            "split": "Eigen 697 test",
        },
        "diode": {
            "env_var": "TERRAVUE_DIODE_DIR",
            "expected": "DIODE val indoor/outdoor splits with validity masks",
            "split": "Official val",
        },
        "eth3d": {
            "env_var": "TERRAVUE_ETH3D_DIR",
            "expected": "ETH3D high-res multi-view/RGB-D scenes",
            "split": "Official test/train",
        },
        "ibims1": {
            "env_var": "TERRAVUE_IBIMS1_DIR",
            "expected": "iBims-1 100 indoor RGB-D images + planar/edge masks",
            "split": "100-image benchmark",
        },
    }

    @classmethod
    def check(cls, name: str, path_override: Optional[str] = None) -> Tuple[bool, str]:
        import os

        spec = cls.SPECS[name]
        p = path_override or os.environ.get(spec["env_var"], "")
        if not p:
            return False, f"Not configured ({spec['env_var']} unset; expected: {spec['expected']})"
        path_obj = pathlib.Path(p)
        if not path_obj.exists():
            return False, f"Path does not exist: {path_obj}"
        return True, str(path_obj)
