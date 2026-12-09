"""Compare ZoeDepth metric output with sparse-calibrated relative depth.

The input CSV is a dataset-normalized manifest with one RGB/depth pair per
scene. Dataset download and format conversion remain the responsibility of
the dataset owner; this runner never downloads or fabricates ground truth.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation


MODEL_IDS = {
    "depth_anything": "depth-anything/Depth-Anything-V2-Small-hf",
    "zoedepth": "Intel/zoedepth-nyu-kitti",
}


def load_manifest(path: pathlib.Path, root: pathlib.Path, split: str) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("split") == split]
    required = {"image_path", "depth_path", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest requires {sorted(required)} and rows for split={split!r}.")
    for row in rows:
        for key in ("image_path", "depth_path"):
            candidate = pathlib.Path(row[key])
            row[key] = str(candidate if candidate.is_absolute() else root / candidate)
            if not pathlib.Path(row[key]).is_file():
                raise FileNotFoundError(f"Manifest {key} does not exist: {row[key]}")
        if row.get("mask_path"):
            mask_path = pathlib.Path(row["mask_path"])
            row["mask_path"] = str(
                mask_path if mask_path.is_absolute() else root / mask_path
            )
            if not pathlib.Path(row["mask_path"]).is_file():
                raise FileNotFoundError(
                    f"Manifest mask_path does not exist: {row['mask_path']}"
                )
        if not row.get("depth_scale"):
            raise ValueError("Each manifest row must provide depth_scale.")
    return rows


def load_depth(path: str, scale: float) -> np.ndarray:
    source = pathlib.Path(path)
    if source.suffix.lower() == ".npy":
        depth = np.load(source).astype(np.float32)
    else:
        depth = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Cannot load depth image: {path}")
        if depth.ndim == 3:
            raise ValueError(f"Depth image must have one channel: {path}")
        depth = depth.astype(np.float32) / float(scale)
    if depth.ndim != 2:
        raise ValueError(f"Depth map must be HxW: {path}")
    return depth


def fit_inverse_depth(raw: np.ndarray, measured_m: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(raw) & (raw > 1e-4) & np.isfinite(measured_m) & (measured_m > 0)
    if np.count_nonzero(valid) < 2 or np.unique(raw[valid]).size < 2:
        raise ValueError("Inverse-depth calibration needs two distinct valid references.")
    design = np.column_stack((raw[valid], np.ones(np.count_nonzero(valid))))
    scale, shift = np.linalg.lstsq(design, 1.0 / measured_m[valid], rcond=None)[0]
    if not np.isfinite(scale) or not np.isfinite(shift) or scale <= 0:
        raise ValueError("Inverse-depth fit produced invalid parameters.")
    return float(scale), float(shift)


def depth_metrics(predicted: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    valid = (
        np.isfinite(predicted) & np.isfinite(truth) &
        (predicted > 0) & (truth > 0) & (truth <= 80)
    )
    if not np.any(valid):
        raise ValueError("No valid held-out depth pixels remain.")
    pred = np.clip(predicted[valid], 1e-3, 80.0)
    gt = truth[valid]
    log_diff = np.log(pred) - np.log(gt)
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "valid_pixels": int(gt.size),
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
        "rmse_m": float(np.sqrt(np.mean((pred - gt) ** 2))),
        "silog": float(100.0 * np.sqrt(max(0.0, np.mean(log_diff ** 2) - np.mean(log_diff) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def run(args: argparse.Namespace) -> Dict[str, object]:
    manifest_path = pathlib.Path(args.manifest).resolve()
    root = pathlib.Path(args.data_root).resolve()
    rows = load_manifest(manifest_path, root, args.split)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    model_id = args.model_id or MODEL_IDS[args.backend]
    local_files_only = not args.download_model
    processor = AutoImageProcessor.from_pretrained(
        model_id, revision=args.revision or None,
        local_files_only=local_files_only,
    )
    if args.backend == "zoedepth":
        from transformers import ZoeDepthForDepthEstimation

        model = ZoeDepthForDepthEstimation.from_pretrained(
            model_id, revision=args.revision or None,
            local_files_only=local_files_only,
        ).eval()
    else:
        model = DepthAnythingForDepthEstimation.from_pretrained(
            model_id, revision=args.revision or None,
            local_files_only=local_files_only,
        ).eval()
    model.to(device)
    rng = np.random.default_rng(args.seed)
    if args.warmup > 0:
        sample_image = cv2.imread(rows[0]["image_path"], cv2.IMREAD_COLOR)
        if sample_image is None:
            raise RuntimeError(f"Cannot load warm-up image: {rows[0]['image_path']}")
        sample_rgb = cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB)
        sample_inputs = processor(images=sample_rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            for _ in range(args.warmup):
                model(**sample_inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    results = []
    for row in rows:
        image_path = row["image_path"]
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Cannot load RGB image: {image_path}")
        truth = load_depth(row["depth_path"], float(row["depth_scale"]))
        if truth.shape != bgr.shape[:2]:
            raise ValueError(f"RGB/depth dimensions differ for {image_path}.")
        if row.get("mask_path"):
            mask = cv2.imread(row["mask_path"], cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise RuntimeError(f"Cannot load validity mask: {row['mask_path']}")
            if mask.shape != truth.shape:
                raise ValueError(f"Validity mask dimensions differ for {image_path}.")
            truth = np.where(mask > 0, truth, np.nan)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        started = time.perf_counter()
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs).predicted_depth
            raw = functional.interpolate(
                output.unsqueeze(1), size=truth.shape, mode="bicubic",
                align_corners=False,
            ).squeeze().float().cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_ms = (time.perf_counter() - started) * 1000.0
        valid = np.isfinite(raw) & np.isfinite(truth) & (truth > 0) & (truth <= 80)
        candidates = np.flatnonzero(valid)
        if candidates.size <= args.reference_count:
            raise ValueError(f"Too few valid pixels for references in {image_path}.")
        references = rng.choice(candidates, size=args.reference_count, replace=False)
        heldout = np.ones(raw.size, dtype=bool)
        heldout[references] = False
        if args.backend == "zoedepth":
            predicted = raw
            method = "zoedepth_metric"
            fit_scale, fit_shift = 1.0, 0.0
        else:
            if args.reference_count < 2:
                raise ValueError("Relative Depth Anything requires >=2 references.")
            fit_scale, fit_shift = fit_inverse_depth(
                raw.ravel()[references], truth.ravel()[references]
            )
            denominator = fit_scale * raw + fit_shift
            predicted = np.divide(
                1.0, denominator, out=np.full_like(raw, np.nan),
                where=np.isfinite(denominator) & (denominator > 1e-4),
            )
            method = "depth_anything_inverse_depth"
        eval_mask = valid & heldout.reshape(truth.shape)
        metrics = depth_metrics(
            np.where(eval_mask, predicted, np.nan), truth
        )
        metrics.update({
            "scene_id": row.get("scene_id", pathlib.Path(image_path).stem),
            "method": method,
            "reference_count": int(args.reference_count),
            "fit_scale": fit_scale,
            "fit_shift": fit_shift,
            "inference_ms": inference_ms,
        })
        results.append(metrics)

    fields = sorted({key for result in results for key in result})
    output_csv = pathlib.Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        commit = "unknown"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    summary = {
        "backend": args.backend,
        "model_id": model_id,
        "revision": args.revision or "model default (not pinned)",
        "device": str(device),
        "split": args.split,
        "dataset_manifest": str(manifest_path),
        "dataset_manifest_sha256": manifest_hash,
        "dataset_root": str(root),
        "seed": args.seed,
        "reference_count": args.reference_count,
        "image_count": len(results),
        "results_csv": str(output_csv.resolve()),
        "git_commit": commit,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "command": " ".join(sys.argv),
        "transformers": __import__("transformers").__version__,
        "warmup_iterations": args.warmup,
        "means": {
            key: float(np.mean([row[key] for row in results]))
            for key in ("abs_rel", "rmse_m", "silog", "delta1", "inference_ms")
        },
        "stds": {
            key: float(np.std([row[key] for row in results], ddof=1))
            for key in ("abs_rel", "rmse_m", "silog", "delta1", "inference_ms")
        } if len(results) > 1 else {},
    }
    pathlib.Path(args.output_json).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="CSV: scene_id,image_path,depth_path,depth_scale,split")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--backend", choices=tuple(MODEL_IDS), required=True)
    parser.add_argument("--model-id", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--reference-count", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()
    if args.reference_count < 0:
        parser.error("--reference-count must be nonnegative")
    try:
        summary = run(args)
    except Exception as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
