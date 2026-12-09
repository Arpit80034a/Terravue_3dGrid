# TerraVue benchmark and collection runbook

## What is and is not automated

The code does not download licensed datasets. `research/scripts/dataset_adapters.py`
currently reports whether expected roots exist; it is **not** a decoder for the
official NYU/KITTI/York/NYU-VP layouts. `research/scripts/eval_model_manifest.py`
is the runnable evaluation entry point after a dataset has been normalized to
the manifest format below. This limitation is deliberate: no dataset files were
present to validate a conversion, so this report does not call those adapters
complete or claim real-benchmark results.

Obtain each dataset from its official project/download page and follow its terms:

- NYU Depth V2: https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html
- KITTI Depth Prediction: https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction
- York Urban Database and NYU-VP: use the dataset's official distribution and
  retain its prescribed test split and annotations.
- Do not commit downloaded images, depth maps, calibration labels, or model
  checkpoints. Set data-root environment variables locally:

```powershell
$env:TERRAVUE_NYU_DEPTH_V2_DIR = "D:\datasets\nyu_depth_v2"
$env:TERRAVUE_KITTI_DIR = "D:\datasets\kitti_depth"
$env:TERRAVUE_YORK_URBAN_DIR = "D:\datasets\york_urban"
$env:TERRAVUE_NYU_VP_DIR = "D:\datasets\nyu_vp"
```

Use the official split, crop, validity mask, and metric-depth conversion. For
NYU, preserve the official depth in metres (or document millimetres as
`depth_scale=1000`). KITTI's official uint16 depth encoding uses the release's
fixed-point scale (commonly 256); preserve its validity mask and record the
conversion in the manifest. Exported floating-point `.npy` depth maps must
already be metres and use `depth_scale=1`. Keep all paths relative to a
local `DATA_ROOT` where possible.

## Canonical manifest for E3/E6/E9

Create `manifest.csv` with these columns:

```csv
scene_id,image_path,depth_path,depth_scale,split,mask_path
nyu_0001,images/nyu_0001.png,depth/nyu_0001.npy,1,test,masks/nyu_0001.png
```

`split` must use official train/validation/test assignment. `mask_path` may be
empty; invalid, zero, non-finite, and >80 m pixels are excluded regardless.
Images, depth maps, and masks must have matching dimensions. For a strict
publication split, choose calibration references from a designated calibration
partition; do not tune thresholds/model choices on test scenes.

Install the existing live/evaluation dependencies in a clean Python
environment (or use the Colab notebook):

```powershell
python -m venv .terravue-venv
.\.terravue-venv\Scripts\python.exe -m pip install -r requirements-live.txt
```

Run both supported model paths on the same scenes, test split, number of
reference pixels, and seed. Supply exact model revisions and retain the output
JSON/CSV and command:

```powershell
.\.terravue-venv\Scripts\python.exe research\scripts\eval_model_manifest.py `
  --manifest D:\datasets\nyu_depth_v2\manifest.csv `
  --data-root D:\datasets\nyu_depth_v2 --split test `
  --backend depth_anything --revision <HUGGING_FACE_COMMIT> `
  --download-model --device auto --reference-count 8 --seed 20261209 --warmup 3 `
  --output-csv research\results\nyu_depth_anything.csv `
  --output-json research\results\nyu_depth_anything.json

.\.terravue-venv\Scripts\python.exe research\scripts\eval_model_manifest.py `
  --manifest D:\datasets\nyu_depth_v2\manifest.csv `
  --data-root D:\datasets\nyu_depth_v2 --split test `
  --backend zoedepth --revision <HUGGING_FACE_COMMIT> `
  --download-model --device auto --reference-count 8 --seed 20261209 --warmup 3 `
  --output-csv research\results\nyu_zoedepth.csv `
  --output-json research\results\nyu_zoedepth.json
```

The runner records AbsRel, RMSE (m), SILog, delta-1, per-image inference time,
model revision, device, commit, seed, command, and manifest SHA-256. It fits an
inverse-depth model to eight randomly sampled valid pixels for Depth Anything;
those pixels are excluded from scored pixels. ZoeDepth is evaluated as
model-provided metric depth on the same held-out pixels. This is a
per-image-reference protocol, not zero-shot transfer. Report this distinction.
Do not compare the two model outputs as an apples-to-apples zero-shot result.

`research/notebooks/colab_model_eval.ipynb` runs the same commands with Drive
storage and GPU selection. Pin `REPO_REVISION` and both Hugging Face model
revisions before running. The E9 timing includes preprocessing/model
inference/output resize and is not full TerraVue capture/render latency.

### York Urban and NYU-VP (E1)

The calibration evaluation suite currently generates synthetic scenes; the
current dataset status helper does not load York/NYU-VP annotation files.
Preserve official camera/VP labels and create an adapter that maps each
benchmark record to image size, annotated homogeneous vanishing points,
intrinsics, and split. Then run the same VP solver for every image and report
focal error, principal-point error, rotation error, rejection rate, and runtime.
Do not treat synthetic `eval_calib_suite.py` results as York/NYU-VP evidence.

## Live M1-M4 and ZoeDepth workflow

The application and worker must use the same camera index; `run_terravue.ps1`
sets the live calibration identity to `webcam:<Camera>`.

```powershell
# Relative DA-V2 + manual measured references:
.\run_terravue.ps1 -Camera 0 -MetricModel inverse

# Camera-height-assisted ground references:
.\run_terravue.ps1 -Camera 0 -MetricModel ground-inverse -CameraHeight 1.42

# ZoeDepth emits model-provided metres; the worker marks this in TVF2.
.\run_terravue.ps1 -Camera 0 -ModelBackend zoedepth -DownloadModel -Device auto
```

For manual calibration, open Live view, choose **Calibration** or press `C` to
capture the current frame, then draw two or more line segments for each
orthogonal VP family. `J` saves a valid VP calibration to
`terravue_live_calibration.json`; `L` returns to live mode. `M` explicitly
enables/disables metric reconstruction, `T` cycles scale/affine/inverse/ground
inverse models, `B` switches default versus compatible calibrated intrinsics,
`P` arms a pixel reference (click the image and enter measured optical-axis
depth in metres in the console), and `H` arms a ground pixel when
`--camera-height` is provided. Keep camera and scene static while collecting
references. References are re-sampled from each unique raw-depth inference.

The app's metric CSV and PLY export (`X`) is blocked unless metric depth is
valid. `E` continues to export per-inference summary rows and excludes repeated
inference IDs by default. Relative AU is explicitly labeled and never used as a
fallback for a requested metric result. ZoeDepth's backend is integrated, but
the model has not been downloaded or run in this workspace; model metric output
is not experimental evidence.

## E8/E10 physical collection

Initialize a blank measurement table and capture a frame/checkerboard with the
existing tool:

```powershell
.\.terravue-venv\Scripts\python.exe research\scripts\capture_annotate.py init-csv `
  --csv research\data\webcam\e8_measurements.csv
.\.terravue-venv\Scripts\python.exe research\scripts\capture_annotate.py capture-frame `
  --camera 0 --width 640 --height 480 `
  --out-image research\data\webcam\scene_001.png
```

Use [E8_COLLECTION_PROTOCOL.md](reports/E8_COLLECTION_PROTOCOL.md) to record
checkerboard intrinsics, camera height, measurement uncertainty, and disjoint
fit/test measurements. For the physical live app, `P` records a measured
optical-axis-depth reference and `H` records ground pixels. No physical values
are generated by either utility. Record 1-2 minutes from a fixed camera for
E10 and retain capture timestamps/inference IDs so duplicate transmissions do
not become independent predictions.

## Existing synthetic experiment commands

These are reproducible controlled-scene evaluations, not a substitute for
external data. Run only after committing the implementation and record the new
manifest commit:

```powershell
.\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite calib
.\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite depth
.\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite bench
.\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite ablation
```

No external benchmark or physical measurement execution is claimed until the
official data is staged, its adapters pass tests, and these exact protocols run
against that data.
