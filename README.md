# TerraVue GRID_GL

TerraVue is an interactive OpenGL 3.3 perspective-grid editor and live,
camera-relative depth viewer. Its Windows C++ application combines photo-based
vanishing-point calibration and calibrated grids with a Python webcam and
Depth Anything V2 worker. The live view displays the camera image, estimated
relative depth, a navigable depth-colored point cloud, and numeric scaled-depth
data.

## Build and run (Windows / MinGW)

The project keeps the checked-in GLFW, GLAD 1, GLM and stb_image dependencies.
From the project root in PowerShell:

```powershell
cmake -S . -B build-mingw -G "MinGW Makefiles"
cmake --build build-mingw
ctest --test-dir build-mingw --output-on-failure
.\build-mingw\GRID_GL.exe ".\texture\input.jpg"
```

Free-grid mode remains available when the image is missing or omitted:

```powershell
.\build-mingw\GRID_GL.exe --no-image
```

To launch live reconstruction, build the C++ application first, then run:

```powershell
.\run_terravue.ps1
```

The script creates a project-local `.terravue-venv`, installs
`requirements-live.txt`, starts the webcam/depth worker, and opens the live
view. By default it uses camera index 0; select another camera with
`.\run_terravue.ps1 -Camera 1`. Use `-InvertDepth` if the estimated near/far
polarity is reversed. The worker requires the
`depth-anything/Depth-Anything-V2-Small-hf` model files to be available in the
local Hugging Face cache; its inference is deliberately offline
(`local_files_only=True`). If the model is not cached, prepare the same
environment used by the launcher and download it once before launching:

```powershell
python -m venv --system-site-packages .terravue-venv
.\.terravue-venv\Scripts\python.exe -m pip install -r requirements-live.txt
.\.terravue-venv\Scripts\python.exe -c "from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation; name='depth-anything/Depth-Anything-V2-Small-hf'; AutoImageProcessor.from_pretrained(name); DepthAnythingForDepthEstimation.from_pretrained(name)"
.\run_terravue.ps1
```

Windows camera privacy settings must allow desktop applications to access the
webcam. The worker streams camera RGB at up to 12 FPS; on a CPU-only machine,
depth inference is typically a few updates per second and reuses the latest
prediction between updates.
The live dashboard uses native OpenGL controls and Windows Segoe UI text; its
window enforces a 960×700 minimum size to keep the controls visible.

An alternate JPG or PNG can be supplied as the first argument. Optional
calibration inputs use image-pixel coordinates and homogeneous VP values:

```powershell
# Synthetic 1280x720 values; replace them with measurements for your image.
.\build-mingw\GRID_GL.exe ".\texture\input.jpg" `
  --focal 1200 --principal 640 360 `
  --vp-x 1344 216 0.6 --vp-y 124.8 787.2 -0.48 --vp-z -166.4 950.4 0.64
```

For a VP at infinity, specify `w=0`. Intrinsics are not uniquely recoverable
from an underconstrained VP set: provide focal length and principal point as
priors where needed. Press `N` in the calibration view to type `x y [w]` for
the selected VP in the launching console.

## Views and controls

- `Tab`: cycle Free Navigation → Photo Calibration → Calibrated Grid Only →
  Live Reconstruction.
- `L`: toggle between live reconstruction and free navigation.
- Free view: left-drag orbit, right-drag pan, wheel zoom; `W/A/S/D` move,
  `Q/E` move vertically, arrows rotate, `R` resets navigation.
- Live view: the interface shows the RGB preview (top left), relative-depth
  visualization (bottom left), and back-projected point cloud (right).
  The top tabs open calibration or grid views. Click and drag the focal-length
  slider, and use the on-screen depth polarity, point-cloud visibility, reset,
  and CSV buttons. Press `L` to return to live view or `Tab` to cycle views.
  Left-drag orbits the cloud, right-drag pans, and the wheel zooms. `[` / `]`
  remain available for focal adjustment; `V` reverses relative-depth polarity.
- Press `E` in live view to toggle appending numeric samples to
  `terravue_scaled_depth.csv` in the working directory. Columns include
  timestamp, image size, center proximity, center/mean/min/max scaled depth
  (arbitrary units), focal length, and model inference rate. The on-screen
  center depth is likewise reported in arbitrary units (AU). The CSV control
  is also available in the Calibration and 3D Grid workspaces; recording state,
  sample count, and write errors are shown in the interface.
- `G`: show/hide grid. `F1/F2/F3`: toggle X/Y/Z lattice families.
- `,` / `.`: grid spacing; `-` / `=`: grid extent; `U` / `I`: world scale.
- `Z` / `X`: free-view field of view. `PageUp/PageDown` and `Home/End` move
  the world-origin anchor.
- Calibration workspace: use the visible X/Y/Z selector, draw two or more
  image line segments for the selected axis, then choose **Estimate from
  lines**. **Place VP on image** or `Shift` + click sets a VP directly; drag a
  visible marker to correct it. The inspector shows selected VP, focal length,
  principal point, and calibration residual/status, and provides focal and
  principal-point controls. The photo overlay can be toggled independently.
- `Ctrl` + arrows nudge the selected VP by 10 image pixels. `Shift` + arrows
  move the principal point by 10 pixels. `[` / `]` adjust focal length.
- `O` toggles the photograph independently of calibration; `;` / `'` adjust
  its opacity. Right-drag pans the image; wheel zooms around the cursor.
- `C` clears VP constraints. `Esc` exits.
- 3D Grid workspace: the inspector controls grid visibility, X/Y/Z line
  families, extent, spacing, world scale, and camera mode. A valid calibration
  locks the grid to the calibrated camera by default; enable **Camera: free
  orbit** to orbit and pan, or use the wheel to change calibrated view distance.
  Without a valid calibration, the workspace uses the free navigation camera.

The navigation camera is independent of the calibration rotation and
intrinsics. The image canvas, VP markers and calibrated projection share the same
aspect-preserving, framebuffer-aware transform. The editor window enforces a
960×700 minimum size so the inspector controls remain visible.

## Geometry and calibration

Grid vertices are actual 3D points `(i d, j d, k d)`. Each enabled axis family
contains a line for every pair of fixed lattice coordinates. Extent is capped
at 40 and each dimension is capped at 81 samples to bound GPU memory; buffers
are rebuilt only when density or family settings change.

For three finite orthogonal vanishing points `v_i=(u_i,v_i,1)` with square
pixels and zero skew, the principal point `c` is recovered as the VP-triangle
orthocenter:

```text
(c - v_x) · (v_y - v_z) = 0
(c - v_y) · (v_x - v_z) = 0
f² = -(v_x - c) · (v_y - c)
```

Invalid, degenerate, or non-positive solutions are rejected with a status
message. Homogeneous coordinates with `w=0` remain directions at infinity.
For known intrinsics, each camera direction is `K^-1 v`; directions are
orthogonalized into a proper rotation, and the angular orthogonality residual
is reported. This uses a Manhattan-world / orthogonal-axis assumption. VP
directions constrain rotation, not translation or absolute scale; the grid
origin and arbitrary world scale are separate controls.

The calibrated OpenGL projection maps the input image's intrinsics into the
letterboxed viewport. Computer-vision camera coordinates `(right, down,
forward)` are converted to OpenGL `(right, up, backward)`. A provisional
camera translation places the grid in front of the camera; it is not a
recovered scene translation.

## Verification and limitations

`terravue_geometry_tests` covers synthetic focal/principal-point recovery,
VP reprojection residuals, near-zenith and infinite directions, degenerate and
underconstrained inputs, finite/infinite line intersections, and bounded
volumetric grid generation.

The live depth map is a learned relative estimate, percentile-normalized on
each frame and mapped to a configurable 1–10 AU depth interval for
back-projection. It is not metric depth: the webcam intrinsics are approximate,
the model polarity may need reversing, and scene-relative normalization can
vary between frames. The current point cloud represents the latest frame; it
does not yet fuse multiple views, recover unseen surfaces, or estimate
absolute scale. CSV values are for relative downstream use and must not be
treated as calibrated physical measurements without external camera/scale
calibration.

The worker and C++ receiver communicate over localhost TCP on port 55372.
If the live UI remains at “Waiting for run_terravue.ps1 depth worker”, check
the worker logs in `%TEMP%\terravue_depth_worker_error.log`, confirm camera
permissions and model cache availability, and ensure the port is not occupied.
