# TerraVue Remaining Work

Priority order below is based on dependency and the attached checklist. The complete 41-row evidence table is [checklist_status.csv](../checklist_status.csv). No new implementation should begin by duplicating the existing calibration and metric-depth helpers.

## P0 - Finish the four method fixes in the application

1. **M1:** Wire raw TVF2 float predictions and the inverse-depth calibration result into the live cloud/HUD/export path. Do not silently fall back to `LegacyAU` for a metric claim. Validate zeros/non-finite pixels with an explicit mask and depth guard.
2. **M2:** Make VP-derived calibration available for the same live camera identity and resolution used by reconstruction. Test the actual K consumed by the point-cloud path. The current photo calibration compatibility guard prevents the common photo-to-webcam transfer.
3. **M3:** Change or justify the worker's `legacy_percentile` default; ensure UI depth and geometry do not silently consume per-frame-normalized proximity when metric/raw depth is expected. Verify TVF2 display mode and unique-inference handling end to end.
4. **M4:** Add a reachable calibration path for physical references or camera-height/ground-plane constraints, fit `liveDepthFit`, and feed that fit to reconstruction. The current `--camera-height` flag sets an unused field.
5. Add application-level tests that cover configuration, calibration selection, actual reconstruction input and expected metric units; helper-only tests are insufficient.

## P1 - Establish reproducible, real-data core evidence

6. Regenerate every manifest and result used in a paper at the current clean commit. Current manifests cite parent `bae99a6` and are not bound to the committed implementation.
7. Stage licensed York Urban/NYU-VP and NYU Depth V2/KITTI datasets; document exact splits, masks, preprocessing and comparators.
8. Complete **E1** with York/NYU-VP and classical plus learned baselines; keep the synthetic oracle and LSD result clearly separated.
9. Complete **E3-E5/E7** on NYU/KITTI. E4 must compute `n*`, `G_ref`, and `S_ref` (currently `n*`/`S_ref` are NA), uncertainty intervals, and all required metrics on held-out data.
10. Run **E6** metric models with compatible model/data protocols; record exact model versions and licenses. No external model values may be substituted for measured runs.
11. Collect **E8**: at least 30 real webcam scenes with laser/tape truth (0.5-5 m), checkerboard calibration, measurement metadata and an auditable split.
12. Finish **E9** with GPU and end-to-end capture/depth/render latency on named hardware. Finish **E10** with the required 1-2 minute live static-camera recording and repeated-prediction exclusion.
13. Execute **A1-A8** and **R1** on at least one real RGB-D set as well as the existing synthetic set. Explicitly label the A5 inverse-depth configuration and investigate missing A1-A3 RMSE/AbsRel entries.

## P2 - Complete additional validation and minimum set

14. **R2** is complete for synthetic focal perturbations; identify it as such.
15. **R3**: stage at least one of DIODE/ETH3D/iBims-1 and outdoor non-Manhattan examples.
16. **R4**: add glass and reflective failure cases; retain sky, low texture and tilted horizon, with quantified failure modes.
17. **R5** is evaluated on synthetic scenes but shows only 23.85% empirical coverage for nominal 95%; either calibrate uncertainty against real residuals or move the uncertainty claim to future work.
18. **R6**: apply fixed seeds, repeat counts, mean/std or CIs, and paired significance tests wherever improvement is claimed; rerun all evidence against the current commit.
19. **R7** requires 5-10 participants, approved consent/ethics process, a completed protocol and anonymized results.
20. Workshop minimum: E1, E3, E4, E8, E9 and A1-A3 currently have **0/8 Done**. Do not represent the current workspace as workshop-ready.

## P3 - Paper preparation (requires source paper)

21. Provide/recover the original TerraVue manuscript and Antigravity master prompt; neither was available in this audit workspace.
22. Verify W1 related-work citations, W2 contribution hypothesis, and W3 bibliography corrections against the real manuscript and bibliography.
23. Replace W4 setup details with current commit-bound manifests, hardware, splits, versions and preprocessing.
24. Perform W5 consolidation on the actual source document; measure the final Springer CCIS page count.
25. Verify and apply each W6 table/figure/reference/drafting correction against the manuscript; existing notes alone do not prove corrections were made.
26. Incorporate only supported results and W7 negative findings; exclude unsupported claims listed in [PAPER_RESULTS.md](PAPER_RESULTS.md).

## P4 - Optional remote-sensing extension

27. RS1-RS5 are Not started: scope GAMUS and baseline licensing; implement DEM GeoTIFF CRS/vertical-datum handling; implement relief-displacement height; run RGB vs RGB+height fusion; then test terrestrial-to-aerial generalization. Consider a separate paper rather than blocking a terrestrial submission.

## Release hygiene

- Keep ignored virtual environments and local cached arrays/checkpoints out of commits.
- The previous implementation commit includes generated build test logs and a tracked Python bytecode file; remove such generated artifacts in a dedicated cleanup change if they are not intentionally needed. Do not include them in an audit/report commit.
- Preserve the source measurement CSV only if it is an intentional research artifact with documented provenance and consent; otherwise move raw capture data out of source control.
