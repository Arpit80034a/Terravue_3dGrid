# Git and Research Update Report

## Repository state

- Repository: `https://github.com/Arpit80034a/Terravue_3dGrid.git`
- Branch: `main`; `origin` fetch/push URL matches the repository above.
- Local HEAD: `506962448374979ca21f0825867b25fc721e67a7` (`Integrate live metric calibration workflow`).
- `origin/main`: `6844ea27f29fc0d28a0c73d3846aba6e82bc192a` (`research update_2`).
- Local branch is one commit ahead and zero behind its upstream. The implementation is committed locally; no push was attempted.
- The new all-suite experiment outputs and refreshed audit artifacts remain uncommitted in the worktree. No unrelated source edits were made after the implementation commit.
- The workspace contains the existing verified workbook copy; a separate original `Terravue_Readiness_Checklist.xlsx` was not present in the repository tree.

## Implementation commit inventory

The implementation was committed before the publication-suite rerun, as required. Relative to its parent, `5069624` adds/modifies the following application and research code:

- **New modules/resources:** `src/geometry/reference_io.cpp`, `src/geometry/reference_io.h`, `research/DATASET_RUNBOOK.md`, `research/notebooks/colab_model_eval.ipynb`, `research/scripts/eval_model_manifest.py`, and `research/tests/test_external_model_eval.py`.
- **Modified application and build files:** `CMakeLists.txt`, `run_terravue.ps1`, `src/main.cpp`, `src/graphics/renderer.cpp`, `src/graphics/renderer.h`, `src/realtime/depth_worker.py`, `src/utils/live_feed.cpp`, and `src/utils/live_feed.h`.
- **Modified integration, test, and protocol files:** `research/README.md`, `research/reports/E8_COLLECTION_PROTOCOL.md`, `research/tests/test_m1_m4_and_replay.py`, `tests/geometry_tests.cpp`, and `tests/live_feed_integration_tests.cpp`.

The changes integrate raw TVF2 predictions with explicit metric/relative reconstruction, live VP capture and K selection, stable display modes and inference identity, physical-reference/ground-plane fitting and metric exports, plus ZoeDepth execution support. The runbook, manifest evaluator, and Colab notebook enable experiments but are not results.

## Rerun artifacts and local changes

The full synthetic suite was rerun with command `research\scripts\eval_cli.py --suite all` against commit `506962448374979ca21f0825867b25fc721e67a7`. [`manifest_all.json`](../manifests/manifest_all.json) records the exact commit, seed, environment, model revisions, configuration, and aggregate output path.

The experiment rerun regenerated or changed:

- Modified figures: `research/figures/e2_rejection_rate_vs_noise.pdf`, `e2_rotation_error_vs_noise.pdf`, `e4_e5_rmse_vs_budget_synthetic.pdf/.png/.svg`, and `r2_focal_sensitivity.pdf`.
- Modified result files: `research/results/a1_a8_ablations_synthetic_rendered.csv`, `e1_synthetic_per_scene.csv`, `e3_e4_e5_summary_synthetic_rendered.csv`, `e3_e4_e5_trials_synthetic_rendered.csv`, `e7_oracle_synthetic_rendered.csv`, `e9_latency_raw_timestamps.csv`, `e9_latency_summary.csv`, `m1_convention_verification.json`, and `r5_uncertainty_validation.csv`.
- Modified failure example: `research/results/failure_examples/r4_tilted_horizon_38deg_rgb.png`.
- New untracked provenance/results: [`manifest_all.json`](../manifests/manifest_all.json) and [`eval_summary_all.json`](../results/eval_summary_all.json).
- Refreshed audit artifacts: `research/checklist_status.csv`, `research/Terravue_Readiness_Checklist_verified.xlsx`, and `research/reports/FINAL_VALIDATION.md`, `PAPER_RESULTS.md`, `REMAINING_TASKS.md`, `GIT_UPDATE_REPORT.md`, and `W1_W7_PAPER_EVIDENCE.md`.

These are intended research deliverables, not datasets or model weights. They have not been staged or committed. Build outputs, the local virtual environment, cached arrays, and model checkpoints are not included in the requested audit deliverables.

The one unpushed commit `5069624` also contains the implementation and research resources listed above; it is ahead of `origin/main`. The current result/report artifacts are additional unstaged, uncommitted changes. There are no staged changes.

## Research status in one view

- The synthetic rerun is provenance-bound to the implementation commit; it is not evidence from NYU/KITTI/York/NYU-VP or physical scenes.
- Checklist status remains 3 Done, 29 In progress, 4 Blocked, and 5 Not started. Workshop minimum: 0/8 Done.
- No benchmark datasets, physical measurement set, GPU run, live static-camera recording, or participant study was produced.
- Original manuscript/master prompt were not available, so paper-specific editing remains unverifiable.

## Suggested commit summary

```text
Refresh TerraVue synthetic evidence and readiness audit

Bind the synthetic suite rerun to the finalized implementation commit and
reconcile all 41 checklist items, publication-safe results, remaining work,
Git provenance, and the verified Excel checklist. Preserve the distinction
between tested implementation, synthetic evidence, and missing real-data or
physical validation.
```

## Push readiness

The implementation commit is locally committed and automated tests passed. The refreshed experiment outputs and audit deliverables are **not yet committed**; review and commit those intended files before publishing the branch. The code can be pushed for review with explicit authorization, but the project is not experimentally ready for workshop or paper-completion claims. No push or commit of the refreshed artifacts was performed in this audit.
