# TerraVue Implementation and Experimental-Readiness Audit

Audit date: 2026-12-10. Evidence is the current checkout, its tracked evaluation artifacts, and the attached 41-item readiness workbook. The original paper PDF and the referenced Antigravity master prompt were not available in this workspace/message; exact paper equations, claims, references, or master-prompt requirements therefore could not be independently checked. The workbook's task descriptions were used as the available checklist authority.

## Repository state

- Repository: `https://github.com/Arpit80034a/Terravue_3dGrid.git`
- Branch: `main`
- Remote: `origin` = `https://github.com/Arpit80034a/Terravue_3dGrid.git`
- HEAD and `origin/main`: `02e80a02e49dea7bfe8e6cfaa7f5535a4294c3f7082` (HEAD is equal to origin; `git rev-list --left-right --count origin/main...HEAD` returned `0 0`).
- Parent commit: `bae99a65f0008f74e8cfaa7f5535a4294c3f7082` (`working_draft`).
- At audit start the tracked worktree was clean. Research scripts, result tables and previous reports were already committed in `02e80a0`; there were no pre-existing uncommitted or untracked non-ignored research files. The generated audit changes are local and uncommitted; see [GIT_UPDATE_REPORT.md](GIT_UPDATE_REPORT.md).
- The manifests and report metadata identify `bae99a6`, not the current source snapshot. Some experiment outputs were generated while the implementation changes were uncommitted. Their numerical values are useful as attributed pilot evidence, but they are not reproducibly bound to the committed `02e80a0` tree until rerun with fresh manifests.

## Implemented code and integration verdict

The prior implementation has not been restarted or duplicated. It adds `src/realtime/metric_calibration.py` and changes the existing calibration, depth, app, worker, live-feed, CMake, and test files. The exact file inventory is in [GIT_UPDATE_REPORT.md](GIT_UPDATE_REPORT.md).

| Checklist fix | Verified code | Connected to functioning live app? | Verdict |
|---|---|---|---|
| M1 inverse-depth / metric depth | C++ and Python provide inverse-depth fitting, scale/affine fitting, and calibrated back-projection. TVF2 carries raw float depth. | **No, not by default.** `App::liveDepthFit` defaults to `LegacyAU`; no code assigns a fitted model. `backProjectCalibratedDepth` then uses the 8-bit proximity fallback and the old arbitrary-unit mapping. | In progress; original requirement not satisfied. |
| M2 VP-derived intrinsics | C++ VP solver, shared calibration data, persistence, resize and camera compatibility checks exist. | **Not demonstrated and not reachable in the standard flow.** The photo calibration is tagged with a `photo:` camera ID, while the live camera uses `webcam:0`; the compatibility guard rejects cross-camera use. A matching calibration JSON can be loaded, but no end-to-end live VP result was produced. | In progress; original requirement not satisfied. |
| M3 temporal normalization | TVF2 inference IDs/timestamps, de-duplication, normalization modes and smoothing exist. | **Partially.** The worker defaults to `legacy_percentile`; the live app's default depth fit consumes the 8-bit proximity buffer. The implementation therefore retains the behavior the checklist says to remove or justify. | In progress; original requirement not satisfied. |
| M4 metric scale | Scale-only, affine, inverse-depth, ground-plane, and known-object-size helper functions exist and are unit-tested. | **No.** `liveDepthFit` is never assigned. `--camera-height` only populates `app.groundPlane`; the plane is not passed into a live fit. No reference-entry/fit workflow is wired to reconstruction. | In progress; original requirement not satisfied. |

These are functional integration gaps, not just missing benchmark data. Passing helper tests does not establish that the normal app uses those helpers.

## Automated verification run for this audit

Run on the current checkout with its existing environment:

| Command | Result |
|---|---|
| `cmake --build build-research --parallel 4` | Current C++ application and test targets rebuilt successfully. Compiler emitted vendored GLM `[[nodiscard]]`-attribute warnings under the configured compiler; no build errors. |
| `ctest --test-dir build-research --output-on-failure` | 2/2 CTest targets passed: geometry and live-feed integration. |
| `.\.terravue-venv\Scripts\python.exe -m unittest discover -s tests -v` | 2/2 application Python tests passed. |
| `.\.terravue-venv\Scripts\python.exe -m unittest discover -s research\tests -v` | 7/7 research/evaluation/replay tests passed. |

The full console output is the audit execution record, not a new experiment result. Existing tracked logs include `research/results/final_ctest.log`, `final_py_unit.log`, and `final_py_research.log`; their contents predate this audit. Focused test source is in `tests/` and `research/tests/`. These tests cover helpers, metrics and a TVF2 replay path; they do not prove the four corrections are activated in the interactive live application.

## Checklist completion

The verified item-by-item evidence, per-task implementation/testing/experiment status, numeric results, source/test/result paths, remaining work, blockers, and original-requirement verdict are in [checklist_status.csv](../checklist_status.csv). The workbook copy is `research/Terravue_Readiness_Checklist_verified.xlsx`.

| Category | Done | In progress | Blocked | Not started | Summary |
|---|---:|---:|---:|---:|---|
| M1-M4 Method fixes | 0/4 | 4 | 0 | 0 | Helpers exist; live app remains on default legacy path. |
| E1-E10 Core experiments | 1/10 | 7 | 2 | 0 | E2 synthetic robustness is complete; external/physical/live experiments are incomplete. |
| A1-A8 Ablations | 0/8 | 8 | 0 | 0 | Rendered synthetic pilots only; no required real RGB-D dataset run. |
| R1-R7 Additional validation | 2/7 | 3 | 2 | 0 | R2 and synthetic R5 evaluation done; real RGB-D/generalization/user-study work remains. |
| RS1-RS5 Remote sensing | 0/5 | 0 | 0 | 5 | No extension experiments implemented or run. |
| W1-W7 Paper preparation | 0/7 | 7 | 0 | 0 | Supporting notes exist; no source manuscript was available to edit or verify. |
| **Total** | **3/41** | **29** | **4** | **5** | **Not ready for experimental-completion or paper-submission claims.** |

### Workshop-minimum eight tasks

The workbook flags E1, E3, E4, E8, E9 and A1-A3. **0/8 are Done.** E1/E3/E4/E9 and A1-A3 are In progress; E8 is Blocked pending measured physical scenes. Synthetic pilots do not satisfy the checklist's real benchmark/real RGB-D/physical-data requirements.

## Data/evidence classification

- **Synthetic controlled experiments:** E1 manual/automatic VP accuracy; E2 line-noise robustness; E3-E5/E7 calibration/reference/geometry pilots; A1-A8; R1 point-cloud metrics; R2 focal sensitivity; R5 uncertainty; failure cases. These are not benchmark-dataset results.
- **Real model inference on synthetic renders:** Depth Anything V2 Small predictions (and a SegFormer output for the semantic ablation) were applied to controlled rendered scenes. This makes the inference real, not the scenes or labels.
- **Real image without ground truth:** `texture/input.jpg` was used for raw output/polarity/clipping inspection. It cannot establish depth accuracy.
- **CPU performance:** Local CPU inference timings are measured for the specified model and host; no GPU or live capture/render latency was measured.
- **Replay pilot:** E10 uses repeated static-image replay with perturbation; it is not the required 1-2 minute physical static-camera sequence.
- **Not run:** York Urban, NYU-VP, NYU Depth V2, KITTI, DIODE, ETH3D, iBims-1, GAMUS, physical tape/laser measurements, GPU performance, and participant study. E6's audit JSON explicitly says published model numbers were not substituted.

## Publication readiness

The only candidate numbers currently support **clearly labeled controlled synthetic analyses** (E2; rendered E3-E5/E7; A1-A8; R2/R5), and a **host-specific CPU inference speed statement** (E9) if its exact machine/software protocol is restored. The E5 result is particularly important as a scoped negative: synthetic geometry helps at two references but degrades at larger budgets. R5 is an under-coverage result, not calibrated uncertainty.

None of these establish the paper's headline real-world metric-depth, reference-efficiency, live VP, or camera-system claims. No NYU/KITTI/York/physical measurement result is present. Avoid presenting proposed features, synthetic pilots, or unverified draft-paper figures as completed real-world validation. Before any claim, rerun with a clean current commit, retain fixed splits and manifests, wire the four fixes to the app, and collect real ground-truth data. See [PAPER_RESULTS.md](PAPER_RESULTS.md) and [REMAINING_TASKS.md](REMAINING_TASKS.md).
