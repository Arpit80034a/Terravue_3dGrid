"""E8 Real Physical Measurement Capture, Checkerboard Calibration, and Annotation Tool.

Produces and validates the canonical E8 CSV schema:
scene_id,camera_id,image_path,width,height,fx,fy,cx,cy,camera_height_m,u,v,
reference_type,measurement_m,measurement_uncertainty_m,role,notes
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from typing import Dict, List

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from realtime.metric_calibration import (  # noqa: E402
    make_checkerboard_calibration,
    fit_inverse_depth,
    fit_scale_only,
    fit_ground_plane_assisted,
    evaluate_depth_fit,
)

E8_COLUMNS = [
    "scene_id",
    "camera_id",
    "image_path",
    "width",
    "height",
    "fx",
    "fy",
    "cx",
    "cy",
    "camera_height_m",
    "u",
    "v",
    "reference_type",
    "measurement_m",
    "measurement_uncertainty_m",
    "role",
    "notes",
]


def init_csv(csv_path: pathlib.Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=E8_COLUMNS)
            writer.writeheader()


def run_checkerboard_calibration(
    images_dir: pathlib.Path,
    cols: int,
    rows: int,
    square_size_m: float,
    camera_id: str,
    out_json: pathlib.Path,
) -> None:
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_m
    objpoints, imgpoints = [], []
    img_shape = None
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_shape = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if found:
            corners2 = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
            )
            objpoints.append(objp)
            imgpoints.append(corners2)
    if len(objpoints) < 3:
        raise RuntimeError(f"Need >=3 valid checkerboard images, found {len(objpoints)} in {images_dir}")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_shape, None, None
    )
    cal = make_checkerboard_calibration(
        float(mtx[0, 0]),
        float(mtx[1, 1]),
        float(mtx[0, 2]),
        float(mtx[1, 2]),
        int(img_shape[0]),
        int(img_shape[1]),
        camera_id=camera_id,
        reprojection_err_px=float(ret),
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cal.save_json(str(out_json))
    print(json.dumps({"reprojection_rmse_px": float(ret), "dist_coeffs": dist.ravel().tolist(), "saved": str(out_json)}, indent=2))


def evaluate_e8_csv(csv_path: pathlib.Path, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf") -> Dict[str, object]:
    """Evaluates collected E8 scenes with disjoint fit/test measurements."""
    if not csv_path.exists():
        return {"status": "Blocked", "reason": f"CSV not found: {csv_path}"}
    rows_by_scene: Dict[str, List[Dict[str, str]]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_by_scene.setdefault(row["scene_id"], []).append(row)
    if not rows_by_scene:
        return {"status": "Blocked", "reason": "No physical measurement rows in CSV"}

    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

    proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
    model = DepthAnythingForDepthEstimation.from_pretrained(model_id, local_files_only=True).eval()

    results = []
    for scene_id, srows in sorted(rows_by_scene.items()):
        img_path = pathlib.Path(srows[0]["image_path"])
        img = cv2.imread(str(img_path))
        if img is None:
            results.append({"scene_id": scene_id, "status": "missing_image"})
            continue
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            pred = model(**proc(images=rgb, return_tensors="pt")).predicted_depth
            raw = F.interpolate(pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False).squeeze().cpu().numpy()

        fit_rows = [r for r in srows if r["role"].strip().lower() == "fit"]
        test_rows = [r for r in srows if r["role"].strip().lower() == "test"]
        if len(fit_rows) < 2 or len(test_rows) < 1:
            results.append({"scene_id": scene_id, "status": "insufficient_fit_or_test"})
            continue

        fit_r = [float(raw[int(float(r["v"])), int(float(r["u"]))]) for r in fit_rows]
        fit_z = [float(r["measurement_m"]) for r in fit_rows]
        fit = fit_inverse_depth(fit_r, fit_z)
        if not fit.valid:
            results.append({"scene_id": scene_id, "status": f"fit_failed:{fit.failure_reason}"})
            continue

        errs = []
        for r in test_rows:
            rv = float(raw[int(float(r["v"])), int(float(r["u"]))])
            gt_z = float(r["measurement_m"])
            pred_z_arr, ok_arr = evaluate_depth_fit(np.array([rv]), fit)
            if ok_arr[0]:
                errs.append(abs(float(pred_z_arr[0]) - gt_z))
        results.append({
            "scene_id": scene_id,
            "status": "ok",
            "n_fit": len(fit_rows),
            "n_test": len(test_rows),
            "mae_m": float(np.mean(errs)) if errs else float("nan"),
        })
    return {"status": "ok", "n_scenes": len(rows_by_scene), "scenes": results}


def main():
    parser = argparse.ArgumentParser(description="E8 physical measurement capture & calibration tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-csv")
    p_init.add_argument("--csv", required=True)

    p_cb = sub.add_parser("calibrate-checkerboard")
    p_cb.add_argument("--images-dir", required=True)
    p_cb.add_argument("--cols", type=int, default=9)
    p_cb.add_argument("--rows", type=int, default=6)
    p_cb.add_argument("--square-m", type=float, default=0.025)
    p_cb.add_argument("--camera-id", default="webcam:0")
    p_cb.add_argument("--out-json", required=True)

    p_cap = sub.add_parser("capture-frame")
    p_cap.add_argument("--camera", type=int, default=0)
    p_cap.add_argument("--width", type=int, default=640)
    p_cap.add_argument("--height", type=int, default=480)
    p_cap.add_argument("--out-image", required=True)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--csv", required=True)
    p_eval.add_argument("--out-json", default="")

    args = parser.parse_args()
    if args.cmd == "init-csv":
        init_csv(pathlib.Path(args.csv))
        print(f"Initialized E8 schema at {args.csv}")
    elif args.cmd == "calibrate-checkerboard":
        run_checkerboard_calibration(
            pathlib.Path(args.images_dir),
            args.cols,
            args.rows,
            args.square_m,
            args.camera_id,
            pathlib.Path(args.out_json),
        )
    elif args.cmd == "capture-frame":
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Cannot capture from camera {args.camera}")
        out = pathlib.Path(args.out_image)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), frame)
        print(f"Saved {out} ({frame.shape[1]}x{frame.shape[0]})")
    elif args.cmd == "evaluate":
        res = evaluate_e8_csv(pathlib.Path(args.csv))
        if args.out_json:
            pathlib.Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
