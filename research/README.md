# TerraVue Research Validation (`research/`)

## Current Phase II status

The original Gate 0 audit below is a historical snapshot, not the current
application state. Phase II adds live raw-depth metric fitting, live-frame VP
capture, reference import/annotation, selectable intrinsics, and metric exports.
Build and automated tests pass, but no real NYU/KITTI/York/NYU-VP or physical
measurement experiment has been run. Read [DATASET_RUNBOOK.md](DATASET_RUNBOOK.md)
for exact dataset staging, model-evaluation, ZoeDepth, and E8/E10 commands.
The ZoeDepth backend is integrated but its weights were not present in the
workspace, so it has not produced measured model results.

## Historical baseline: Gate 0 audit

- Target repository: `https://github.com/Arpit80034a/Terravue_3dGrid.git`
- The baseline was commit `bae99a65f0008f74e8cfaa7f5535a4294c3f7082`;
  current provenance is recorded in `reports/GIT_UPDATE_REPORT.md`.

## Directory Mapping
- `research/README.md`: Audit summary, reproducibility commands, and directory conventions.
- `research/checklist_status.csv`: Machine-readable tracker for all 41 checklist IDs (`M1–M4`, `E1–E10`, `A1–A8`, `R1–R7`, `RS1–RS5`, `W1–W7`).
- `research/configs/`: JSON/YAML experiment configurations and deterministic seeds.
- `research/scripts/`: Headless evaluation CLI (`eval_cli.py`), dataset adapters, calibration parity checks, plotting (`pycairo` vector PDF/SVG + PNG), and webcam capture/annotation tool (`capture_annotate.py`).
- `research/tests/`: Automated Python test suites validating M1–M4, E1–E10, A1–A8, R1–R7, and production C++/Python parity.
- `research/results/`: Per-image and aggregated CSV/JSON metrics, raw logs, and failure examples.
- `research/figures/`: Publication vector figures (`.pdf`, `.svg`) and `.png` previews.
- `research/manifests/`: Run manifests recording exact CLI command, git commit SHA, seed, config, hardware, and library versions.
- `research/reports/`: `FINAL_VALIDATION.md`, `PAPER_RESULTS.md`, user-study protocol/consent templates (`R7`), and writing evidence (`W1–W7`).

## Gate 0 Baseline Audit Summary (Code Line References)
1. **576 px hardcoded default**: `src/geometry/depth.cpp:28-29` falls back to `width * 0.9f` (`640 * 0.9 = 576 px`) and always uses principal point `(width * 0.5f, height * 0.5f)` (`depth.cpp:30-31`). `src/main.cpp:504-505,739-740,1293-1294` initializes `liveFocalLength = liveFrame.width * 0.9f` independently of `app.calibration` (`src/calibration/perspective.cpp:115-217`).
2. **Depth polarity & inverse-depth mapping (M1)**: `src/realtime/depth_worker.py:15,109-116` runs `depth-anything/Depth-Anything-V2-Small-hf` (relative inverse-depth / disparity-like output: larger values = closer surfaces), then immediately quantizes via `depth_to_proximity()` (`depth_worker.py:19-31`) to `uint8 [0, 255]` and discards the `float32` tensor. `src/geometry/depth.cpp:7-16` then maps `uint8` proximity linearly to `[minimumScale, maximumScale]` (`1.0–10.0` AU), treating inverse depth as linear depth (`Z = zmax - amount*(zmax-zmin)`), causing projective distortion (curved floors).
3. **Per-frame percentile normalization & reused predictions (M3)**: `depth_to_proximity()` (`depth_worker.py:24-27`) normalizes each frame independently using `(2.0, 98.0)` percentiles, causing temporal scale drift. Furthermore, `run_worker` (`depth_worker.py:140-161`) transmits packets over `127.0.0.1:55372` (`TVF1` header: `4sIIff`, 20 bytes) at `stream_fps=12` even when inference has not updated, without `inference_id` or timestamp; `src/main.cpp:513-555,2209-2218` logs every received packet to `terravue_scaled_depth.csv` using `glfwGetTime()`, duplicating predictions (confirmed in the uncommitted 11,874-row `terravue_scaled_depth.csv`).
4. **Metric calibration gap (M4)**: Paper Sections IX and XII formulate scale-only, affine, inverse-depth, ground-plane, known-size, and uncertainty propagation equations, none of which exist in `src/` at baseline.
