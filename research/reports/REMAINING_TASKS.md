# TerraVue Remaining Work

The current implementation is integrated and its available unit/integration suites pass. Remaining work is primarily physical/live verification and real-data research; do not duplicate the implemented calibration and export modules. The 41-row evidence table is [`checklist_status.csv`](../checklist_status.csv).

## P0 - Verify M1-M4 on a real camera and physical references

1. Exercise the live capture/VP workflow, verify camera identity and resolution, and compare default, independently measured, and VP-derived intrinsics on the same live image. The code path and exact-K integration test exist; no physical webcam session has been recorded.
2. Select metric mode and use physical references to fit each supported model. Verify reported validity, reference count, residuals, units, invalid-prediction rejection, metric CSV, and PLY coordinates against tape/laser measurements.
3. Use camera height and ground pixels on a measured scene; verify the fitted plane and output independently. The current synthetic result is not physical validation.
4. Record a 1-2 minute static-camera sequence. Compare raw, fixed-reference, legacy-percentile, and smoothed modes while checking unique inference IDs/timestamps through worker, receiver, renderer, and CSV.

## P1 - Complete core real-data experiments

5. Acquire and stage the documented NYU Depth V2, KITTI Depth, York Urban, and NYU-VP datasets under the runbook's expected paths. Confirm licenses and exact official splits/masks before running.
6. Run E1 on York Urban and NYU-VP, compare automatic VP calibration against baselines, and address the current synthetic 37.5% estimator failure rate and large focal error. Evaluate line filtering, robust clustering, orthogonality, degeneracy detection, confidence/rejection, and manual correction without tuning on held-out data.
7. Run E3-E5/E7 on NYU/KITTI with held-out references and pixels. E4 must define and compute `n*`, `G_ref`, and `S_ref` at the declared 0.5 m threshold. For E5, compare fixed and adaptive geometry weights using a separate validation protocol; do not tune on test data.
8. Run E6 model comparisons on the same data/splits and report pinned model revisions. ZoeDepth integration exists, but weights were not downloaded or evaluated; the Colab notebook is only a run path.
9. Run A1-A8 and R1 on at least one real RGB-D dataset. Execute the requested affine configuration for A5 separately from inverse-depth and keep all eight ablations in progress until this evidence exists.

## P2 - Physical, performance, and statistical evidence

10. Collect at least 30 measured webcam scenes for E8; add checkerboard intrinsics, camera-height measurements, physical references, and a held-out split. The capture utility, CSV template, and instructions exist, but no physical data may be fabricated.
11. Finish E9 with GPU and capture/depth/render latency on named hardware. Current E9 numbers are CPU inference/replay only.
12. Finish E10 with the live static-camera recording rather than replay. Confirm IDs/timestamps and compute temporal metrics over unique inferences only.
13. R3 needs a real generalization set (e.g. DIODE, ETH3D, or iBims-1) and outdoor non-Manhattan examples.
14. R4 needs quantified glass and reflective cases in addition to the three recorded failure examples.
15. R5 is a negative synthetic result (`C95=19.56%` for a nominal 95% interval). Calibrate uncertainty against independent real residuals or move the uncertainty claim to future work.
16. R6 needs comparison-wise statistical tests and uncertainty intervals for claims on real data; the current rerun provides paired E5 tests only for n=2,4,8.
17. R7 requires 5-10 participants, ethics/consent approval, an executed protocol, and anonymized results.

## Workshop minimum

The eight flagged minimum items are E1, E3, E4, E8, E9, and A1-A3. **0/8 are Done.** E1/E3/E4/E9 and A1-A3 are In progress; E8 is Blocked pending physical measurements. Do not describe the current workspace as workshop-ready.

## Paper and remote-sensing scope

18. Recover the original TerraVue manuscript and Antigravity master prompt. They were unavailable in this workspace, so W1-W7 are not verified edits to the actual paper.
19. Use only scoped, provenance-bound results from [`PAPER_RESULTS.md`](PAPER_RESULTS.md); explicitly label synthetic and host-specific evidence and preserve negative results.
20. W4 now has a manifest bound to implementation commit `506962448374979ca21f0825867b25fc721e67a7`; add real split/preprocessing details when datasets are available.
21. RS1-RS5 remain Not started. Do not prioritize them before the terrestrial pipeline and real-data experiments are validated.

## Collection and reproducibility resources already present

- [`DATASET_RUNBOOK.md`](../DATASET_RUNBOOK.md): dataset staging expectations, normalized inputs, execution guidance, live calibration, and E8/E10 collection.
- [`E8_COLLECTION_PROTOCOL.md`](E8_COLLECTION_PROTOCOL.md): physical collection protocol and measurement guidance.
- [`colab_model_eval.ipynb`](../notebooks/colab_model_eval.ipynb) and [`eval_model_manifest.py`](../scripts/eval_model_manifest.py): comparative-model execution support, not model results.
- [`manifest_all.json`](../manifests/manifest_all.json): current suite command, implementation commit, environment, seed, model revisions, and summary output.
