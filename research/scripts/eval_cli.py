"""Headless TerraVue research evaluation CLI.

Executes reproducible Gate 1-4 evaluations using the production calibration
and depth fitting implementations, writing manifests, CSV/JSON artifacts,
and vector PDF/SVG + PNG figures.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import platform
import subprocess
import sys
from typing import Any, Dict

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from eval_calib_suite import run_e1, run_e2, run_r2  # noqa: E402
from eval_depth_suite import (  # noqa: E402
    run_ablations_and_r,
    run_e10_temporal_pilot,
    run_e3_e4_e5_e7,
    run_e6_audit,
    run_e9_latency,
    verify_m1,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _write_manifest(
    manifests_dir: pathlib.Path,
    tag: str,
    command: str,
    config: Dict[str, Any],
    outputs: Dict[str, Any],
) -> pathlib.Path:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "tag": tag,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "command": command,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "numpy": np.__version__,
        "config": config,
        "outputs": outputs,
    }
    p = manifests_dir / f"manifest_{tag}.json"
    p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return p


def main() -> int:
    parser = argparse.ArgumentParser(description="TerraVue headless evaluation CLI")
    parser.add_argument(
        "--config",
        default=str(ROOT / "research" / "configs" / "default_eval.json"),
    )
    parser.add_argument(
        "--suite",
        choices=("all", "m1", "calib", "depth", "bench", "ablation"),
        default="all",
    )
    args = parser.parse_args()

    cfg = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 20261209))

    results_dir = ROOT / "research" / "results"
    figures_dir = ROOT / "research" / "figures"
    manifests_dir = ROOT / "research" / "manifests"
    cache_dir = results_dir / "cache"

    summary: Dict[str, Any] = {}
    if args.suite in ("all", "m1"):
        summary["M1"] = verify_m1(results_dir, cache_dir, seed=seed)
    if args.suite in ("all", "calib"):
        summary["E1"] = run_e1(results_dir, figures_dir, seed=seed)
        summary["E2"] = run_e2(
            results_dir,
            figures_dir,
            sigmas=cfg["e2_noise_sigmas_px"],
            trials=int(cfg["e2_trials_per_level"]),
            seed=seed,
        )
        summary["R2"] = run_r2(
            results_dir,
            figures_dir,
            perturb_pcts=cfg["r2_focal_perturb_pcts"],
            seed=seed,
        )
    if args.suite in ("all", "depth"):
        summary["E3_E4_E5_E7"] = run_e3_e4_e5_e7(
            results_dir,
            figures_dir,
            cache_dir,
            budgets=cfg["e4_budgets"],
            trials=int(cfg["e4_trials"]),
            target_rmse_m=float(cfg["e4_target_rmse_m"]),
            heldout_count=int(cfg["e4_heldout_count"]),
            seed=seed,
        )
        summary["E6"] = run_e6_audit(results_dir)
    if args.suite in ("all", "bench"):
        summary["E9"] = run_e9_latency(
            results_dir,
            resolutions=cfg["e9_resolutions"],
            warmup=int(cfg["e9_warmup"]),
            runs=int(cfg["e9_runs"]),
        )
        summary["E10"] = run_e10_temporal_pilot(
            results_dir,
            n_frames=int(cfg["e10_replay_frames"]),
            seed=seed,
        )
    if args.suite in ("all", "ablation"):
        summary["Ablations_and_R"] = run_ablations_and_r(
            results_dir,
            cache_dir,
            figures_dir,
            seed=seed,
        )

    out_json = results_dir / f"eval_summary_{args.suite}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest_path = _write_manifest(
        manifests_dir,
        tag=args.suite,
        command=" ".join(sys.argv),
        config=cfg,
        outputs={"summary_json": str(out_json)},
    )
    print(f"Completed suite '{args.suite}'. Summary: {out_json} | Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
