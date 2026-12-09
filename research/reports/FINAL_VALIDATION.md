# TerraVue Research Validation — Final Report (`FINAL_VALIDATION.md`)

## 1. Mission & Scope Compliance
- Worked exclusively inside `e:\GRID_GL` (`https://github.com/Arpit80034a/Terravue_3dGrid.git`, commit `bae99a65f0008f74e8cfaa7f5535a4294c3f7082`).
- Preserved all four OpenGL workspaces, existing CMake/CTest targets, `run_terravue.ps1`, and uncommitted baseline artifacts (`build-mingw/`, `terravue_scaled_depth.csv`).
- Did not touch `E:\TerraVue_V1` or any external repository.
- **Git branch note:** Creating `research/metric-validation` failed inside the sandbox (`fatal: cannot lock ref 'refs/heads/research/metric-validation'`); run `git checkout -b research/metric-validation` externally to commit these changes onto the validation branch.

## 2. Changed & Added Files
### Production C++ / Python Fixes (Gate 1: M1–M4)
- [perspective.h](file:///e:/GRID_GL/src/calibration/perspective.h) & [perspective.cpp](file:///e:/GRID_GL/src/calibration/perspective.cpp): Added shared `Calibration` metadata (`CameraIntrinsics K`, `CalibrationSource`, `cameraId`, `imageWidth/Height`, SO(3) & orthogonality diagnostics, `metricScaleValid=false`), `makeDefaultCalibration`, `makeCheckerboardCalibration`, `rescaleCalibration` (crop+resize), `canApplyCalibrationToCamera` (unrelated-camera guard), `backProjectPixel`/`projectPointCV`, and JSON load/save.
- [depth.h](file:///e:/GRID_GL/src/geometry/depth.h) & [depth.cpp](file:///e:/GRID_GL/src/geometry/depth.cpp): Added explicit `DepthPolarity` & `computeDepthProxy`, weighted `fitScaleOnly`, `fitAffine`, `fitInverseDepth` ($1/Z = a r + b$), `intersectGroundPlaneRay`, `fitGroundPlaneAssisted` (Huber IRLS), `fitKnownObjectSize`, Euclidean range vs optical-axis $Z$ conversion, `DepthDisplayNormalizer` (`LegacyPercentile`, `Raw`, `FixedReference`, `Smoothed` with `reset()`), and `backProjectCalibratedDepth`.
- [live_feed.h](file:///e:/GRID_GL/src/utils/live_feed.h) & [live_feed.cpp](file:///e:/GRID_GL/src/utils/live_feed.cpp): Added `TVF2` 56-byte header decoding alongside backwards-compatible `TVF1`, preserving `float32` `rawDepth`, `inferenceId`, `captureTimestampMs`, `inferenceTimestampMs`, and `isNewInference` deduplication.
- [main.cpp](file:///e:/GRID_GL/src/main.cpp): Wired shared `liveCalibration` & `liveDepthFit` to reconstruction & CSV export; replaced hardcoded `width * 0.9f` (576 px) bypass with `activeLiveCalibration(app)`; added `--calib-json`, `--camera-id`, `--camera-height`, `--host`, `--port`, `--log-repeated-frames`; updated HUD to display active calibration source and `AU` vs `m` units; deduplicated repeated predictions in CSV export.
- [metric_calibration.py](file:///e:/GRID_GL/src/realtime/metric_calibration.py) & [depth_worker.py](file:///e:/GRID_GL/src/realtime/depth_worker.py): Shared Python calibration/metric/normalization/uncertainty/semantic-reg module; upgraded worker to emit `TVF2` with raw `float32` depth, unique `inference_id`, monotonic timestamps, M3 normalization modes, and `--replay-image` / `--replay-dir` / `--wait-first-inference` support.
- [CMakeLists.txt](file:///e:/GRID_GL/CMakeLists.txt), [geometry_tests.cpp](file:///e:/GRID_GL/tests/geometry_tests.cpp), [live_feed_integration_tests.cpp](file:///e:/GRID_GL/tests/live_feed_integration_tests.cpp): Expanded CTest suite to verify M1–M4 and live `TVF2` socket decoding.

### Research Infrastructure & Deliverables (`research/` & `.gitignore`)
- [.gitignore](file:///e:/GRID_GL/.gitignore), [README.md](file:///e:/GRID_GL/research/README.md), [checklist_status.csv](file:///e:/GRID_GL/research/checklist_status.csv)
- Config & Scripts: [default_eval.json](file:///e:/GRID_GL/research/configs/default_eval.json), [eval_cli.py](file:///e:/GRID_GL/research/scripts/eval_cli.py), [eval_calib_suite.py](file:///e:/GRID_GL/research/scripts/eval_calib_suite.py), [eval_depth_suite.py](file:///e:/GRID_GL/research/scripts/eval_depth_suite.py), [eval_metrics.py](file:///e:/GRID_GL/research/scripts/eval_metrics.py), [dataset_adapters.py](file:///e:/GRID_GL/research/scripts/dataset_adapters.py), [plot_cairo.py](file:///e:/GRID_GL/research/scripts/plot_cairo.py), [capture_annotate.py](file:///e:/GRID_GL/research/scripts/capture_annotate.py)
- Tests: [test_m1_m4_and_replay.py](file:///e:/GRID_GL/research/tests/test_m1_m4_and_replay.py), [test_eval_pipeline.py](file:///e:/GRID_GL/research/tests/test_eval_pipeline.py)
- Reports & Protocols: [PAPER_RESULTS.md](file:///e:/GRID_GL/research/reports/PAPER_RESULTS.md), [W1_W7_PAPER_EVIDENCE.md](file:///e:/GRID_GL/research/reports/W1_W7_PAPER_EVIDENCE.md), [E8_COLLECTION_PROTOCOL.md](file:///e:/GRID_GL/research/reports/E8_COLLECTION_PROTOCOL.md), [R7_USER_STUDY_PROTOCOL.md](file:///e:/GRID_GL/research/reports/R7_USER_STUDY_PROTOCOL.md)

## 3. Final Verification Test Results
- **CTest (`build-research`):** `2/2` suites passed (`terravue_geometry_tests` in 0.04s, `terravue_live_feed_tests` in 0.14s; total 0.19s).
- **Python baseline unit tests (`tests/`):** `2/2` passed (`test_live_depth_worker.py`).
- **Python research & replay tests (`research/tests/`):** `7/7` passed (`test_m1_m4_and_replay.py` + `test_eval_pipeline.py`, including live `depth_worker.py --replay-image` `TVF2` socket end-to-end).

## 4. Exact Blockers & Required Human Actions
1. **External Benchmarks (`E1` YorkUrban/NYU-VP, `E3–E7` NYU Depth V2/KITTI, `R3` DIODE/ETH3D/iBims-1, `E6` zero-shot metric models):** Offline CPU environment has no local benchmark datasets or external metric checkpoints. Action: download datasets/weights, set `TERRAVUE_*_DIR` environment variables, and re-run `eval_cli.py`.
2. **Real Physical Webcam Dataset (`E8`):** Requires 30+ user-measured scenes (0.5–5 m) + checkerboard calibration following [E8_COLLECTION_PROTOCOL.md](file:///e:/GRID_GL/research/reports/E8_COLLECTION_PROTOCOL.md).
3. **GPU Benchmarks (`E9` GPU) & Live Webcam Stability (`E10` live 60–120s):** No CUDA GPU detected (`torch.cuda.is_available() == False`) and live webcam capture requires user hardware/permissions.
4. **User Study (`R7`):** Requires 5–10 human participants and institutional ethics approval per [R7_USER_STUDY_PROTOCOL.md](file:///e:/GRID_GL/research/reports/R7_USER_STUDY_PROTOCOL.md).
5. **Workbook Copy (`.xlsx`):** `Terravue_Readiness_Checklist.xlsx` was supplied in prompt context rather than as a local `.xlsx` file on disk (`openpyxl` is also not installed offline); all 41 statuses are tracked in [checklist_status.csv](file:///e:/GRID_GL/research/checklist_status.csv). Provide the local `.xlsx` path if you want a separate updated workbook generated.
6. **Optional Remote Sensing (`RS1–RS5`):** Deferred to future work per Gate 5 so terrestrial conference validation is not blocked.
