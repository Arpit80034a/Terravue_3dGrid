# E8 Real Physical Measurement Data-Collection Protocol

**Status:** Blocked pending user physical data collection (30+ scenes, 0.5–5 m).
**Tooling:** [capture_annotate.py](../scripts/capture_annotate.py)

## 1. Independent Checkerboard Calibration
1. Print a standard 9×6 inner-corner checkerboard and measure the exact square size (e.g., `0.025 m`).
2. Capture 15–25 sharp images at the target resolution (e.g., `640x480`) covering diverse tilts and image corners into `research/data/webcam/checkerboard/`.
3. Run:
   ```powershell
   .\.terravue-venv\Scripts\python.exe research\scripts\capture_annotate.py calibrate-checkerboard `
     --images-dir research\data\webcam\checkerboard `
     --cols 9 --rows 6 --square-m 0.025 --camera-id "webcam:0" `
     --out-json research\data\webcam\calib_webcam0.json
   ```
   Verify `reprojection_rmse_px < 0.5` px.

## 2. Scene Capture Requirements (30+ Scenes, 0.5–5.0 m)
- Capture 30+ distinct scenes (indoor Manhattan rooms, corridors, tabletop objects, outdoor structured facades, and at least 5 non-Manhattan/challenging scenes).
- Measure camera optical-center height above the floor (`camera_height_m`) with a tape measure or laser rangefinder when ground-plane calibration is tested.
- For each scene, record:
  - At least **2–4 disjoint `fit` reference measurements** (`role=fit`, e.g., laser distance to distinct surfaces at near/mid/far depth, or known object endpoints).
  - At least **4–6 disjoint `test` measurements** (`role=test`, held-out distances and object lengths across `0.5–5.0 m`, never used for fitting!).
  - Measurement uncertainty (`measurement_uncertainty_m`, e.g., `0.003 m` for laser meter, `0.01 m` for tape).

## 3. CSV Schema & Evaluation
Initialize the CSV with:
```powershell
.\.terravue-venv\Scripts\python.exe research\scripts\capture_annotate.py init-csv --csv research\data\webcam\e8_measurements.csv
```
Required columns:
`scene_id,camera_id,image_path,width,height,fx,fy,cx,cy,camera_height_m,u,v,reference_type,measurement_m,measurement_uncertainty_m,role,notes`

Once populated, evaluate with:
```powershell
.\.terravue-venv\Scripts\python.exe research\scripts\capture_annotate.py evaluate `
  --csv research\data\webcam\e8_measurements.csv `
  --out-json research\results\e8_real_measurements.json
```

The live app also supports captured-frame annotations for a stationary webcam:
press `C` in Live view, then use `P` and click a calibration-image pixel to
enter its measured optical-axis depth in metres. With `--camera-height <m>`,
`H` arms ground-pixel annotation. These references are resampled from each
unique TVF2 inference; keep the camera/scene fixed and do not enter held-out
test measurements as fit references. Press `M` to request metric mode; invalid
fits withhold metric reconstruction and export rather than reverting to AU.

No physical measurement has been collected in this workspace. The protocol is
for data collection only; it is not E8 experimental evidence.
