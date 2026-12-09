# TerraVue Results: Evidence and Publication Limits

This report distinguishes measured artifact values from proposed work. Unless stated otherwise, the experiment CSV/JSON artifacts are synthetic controlled-scene results and are not measurements on NYU, KITTI, York Urban, or a physical calibration set. The repository manifests cite parent commit `bae99a65f0008f74e8cfaa7f5535a4294c3f7082`, while the current source is `02e80a02e49dea7bfe8e6cfaa7f5535a4294c3f7082`; rerun before making reproducibility claims.

## Results that exist

### M1 raw-depth convention check

`research/results/m1_convention_verification.json` records four controlled rendered rooms with Pearson correlation `corr(r, 1/Z) = +0.9324` and `corr(r, Z) = -0.9535` for Depth Anything V2 Small output `r`. The repository image `texture/input.jpg` has min `-0.2818`, max `2.6759`, and `32.90%` nonpositive/clipped values; the reported single-frame CPU inference was `406.14 ms`. This supports the polarity observation and warns against unmasked `1/r`; it is not metric-depth accuracy. The report's live code audit finds that the application still defaults to `LegacyAU`.

### E1-E2 camera calibration

- **E1, synthetic only** (`e1_synthetic_per_scene.csv`, `eval_summary_calib.json`): eight scenes. Manual/oracle lines succeed in 8/8, with mean `Ef=1.56e-11%`, `Ec=2.37e-10 px`, `ER=2.13e-7 deg`, and `2.48 ms`. Automatic LSD/RANSAC succeeds in 5/8 (37.5% failure); among successes mean `Ef=37.13%`, `Ec=538.32 px`, and `ER=10.82 deg`, with `191.81 ms` mean runtime. The oracle figures are a controlled upper bound, not a real calibration benchmark. York Urban and NYU-VP were not available.
- **E2, synthetic noise sweep** (`e2_noise_robustness.csv`): 100 trials for each sigma in `{0, 0.5, 1, 2, 3, 5}` px and each of three regimes. At 5 px, well-conditioned `ER=1.831 deg` with 0% rejection; near-degenerate cases have `ER=7.635 deg` and 39% rejection; the infinite-VP/prior regime has `ER=2.846 deg` and 0% rejection. This meets the checklist's synthetic noise experiment; it does not show real-scene accuracy.

### E3-E5 and E7 depth/reference pilots

The source is `e3_e4_e5_summary_synthetic_rendered.csv`, the trial-level table, and `e7_oracle_synthetic_rendered.csv`. These are 12 rendered Manhattan rooms with real DA-V2 Small inference, 20 trials per budget/scene, and held-out rendered pixels.

- **E3 at 8 references:** scale-only RMSE `4.153 m` (AbsRel `0.571`, delta1 `0.167`); affine `1.710 m` (`0.195`, `0.742`); inverse-depth `0.787 m` (`0.096`, `0.914`, SILog `11.99`). Not NYU/KITTI performance.
- **E4 reference sweep, inverse-depth RMSE:** `n=2: 2.608 m`, `4: 1.153 m`, `8: 0.787 m`, `16: 0.665 m`, `32: 0.637 m`. At `n=1`, the inverse-depth fit is unidentifiable. Although the requested budgets and repeated trials ran, `n*` and `S_ref` are recorded as `NA`; this is incomplete even as an E4 report.
- **E5 geometry comparison:** at `n=1`, inverse-depth is unidentifiable while known-plane geometry succeeds in 238/240 trials with RMSE `1.408 m`. At `n=2`, geometry changes RMSE `2.608 -> 1.094 m`, `G_ref=+58.05%`, paired Wilcoxon `p=0.00488` across 12 scenes. At `n=4`, `1.153 -> 1.019 m` (`+11.61%`, `p=0.850`). At `n=8`, geometry is worse (`0.787 -> 0.911 m`, `G_ref=-15.84%`, `p=0.110`); at 16 and 32 references `G_ref=-13.24%` and `-8.12%`. This is a domain-limited synthetic result and includes the downside.
- **E7 dense oracle RMSE:** median-scaling proxy `11.488 m`; dense scale `3.050 m`; dense affine `0.997 m`; dense inverse-depth `0.582 m`. This is an oracle upper bound using test-mask information, not an available inference-time method.
- **Missing:** NYU Depth V2, KITTI, and the E6 model comparisons.

### E8-E10 physical validation and runtime

- **E8:** no measurement table exists. `e8_real_measurements.json` reports `Blocked` because `research/data/webcam/e8_measurements.csv` is absent. No physical-scene performance number is available.
- **E9 CPU only** (`e9_latency_summary.csv`): DA-V2 Small, inference size 224, four CPU threads, 3 warm-ups and 12 runs. Mean inference `321.85 +/- 1.57 ms`, p95 `324.35 ms`, `3.11` FPS, RSS `552.8 MB` at 320x240; `333.27 +/- 10.93 ms`, p95 `355.71 ms`, `3.00` FPS, `556.8 MB` at 640x480; `467.14 +/- 17.32 ms`, p95 `497.99 ms`, `2.14` FPS, `605.4 MB` at 1280x720. These are host-specific inference-only results, not full capture/depth/render throughput. GPU is unavailable.
- **E10 replay pilot** (`e10_temporal_stability_pilot.csv`): 25 unique static-image replay inferences. Mean `E_t` is `0.03984 AU` legacy, `0.03123 AU` fixed-reference, and `0.00925 AU` smoothed; static-center `sigma_c`/CV are zero by construction. The old CSV audit estimates 68.28% duplicate rows (11,869 total, 3,765 unique). Neither fact substitutes for the requested 1-2 minute live static-camera capture.

### A1-A8 and R1/R2/R4/R5

- **A1-A3**, 12 synthetic renders: A1 default K `CD^2=161.19`, `F@0.25=0.178`; A2 independently set true K and A3 VP K each `CD^2=158.78`, `F@0.25=0.194`. These are scale-invariant/oracle point-cloud metrics; their RMSE/AbsRel have `n=0` in the summary, so do not claim those metrics.
- **A4-A8**, synthetic renders: A4 one-reference scale RMSE `7.915 m`; A5 four-reference inverse-depth `1.212 m`; A6 ground plane `1.287 m`; A7 semantic regularization `1.286 m`; A8 uncertainty configuration `1.287 m`. No real RGB-D validation exists. A5's recorded configuration is inverse-depth, not an affine model.
- **R1**, synthetic point cloud: `CD^2=2.567`, `F@0.25=0.321` (12 scenes). No NYU/ScanNet/physical RGB-D.
- **R2**, synthetic focal perturbation: at `-30%`, horizontal-span error `41.79%` and wall-floor angle error `2.04 deg`; at `+30%`, `22.31%` and `0.84 deg`. CSV and vector figure exist.
- **R4**, three recorded failure cases: low-texture uniform sky (insufficient LSD segments), 38-degree tilted horizon with plane-prior RMSE `4.742 m`, and sky/raw-depth clipping on `texture/input.jpg` at about 32.9%. No glass or reflective-surface case is recorded.
- **R5**, synthetic uncertainty (12 scenes): NLL `18.97`, empirical `C95=23.85%`, coverage error `0.711`. This is a negative result showing severe under-coverage, not a calibrated 95% confidence claim.

## Results usable in a Springer CCIS manuscript

**Potentially usable only when explicitly labeled and the stale provenance is corrected by rerun:**

1. E2 synthetic robustness curves and rejection results.
2. E1 synthetic oracle-versus-automatic failure analysis, clearly labeled as synthetic and with the oracle baseline not presented as a deployable method.
3. E3-E5/E7 synthetic rendered pilots, with scene/trial protocol, split, and limitation stated; E5's negative crossover should be retained.
4. A1-A8/R1/R2/R5 as synthetic analyses only; disclose A1-A3 RMSE/AbsRel missing, A5's actual model is inverse-depth, and R5 is under-calibrated.
5. E9 local CPU inference figures only with exact hardware, package/model revisions, and inference-only definition restored from a current manifest.
6. Raw polarity/clipping statistics on `texture/input.jpg` as an example, never as ground-truth depth validation.

**Not supported for paper claims:** superiority to NYU/KITTI or metric baselines; York/NYU-VP accuracy; real physical distance errors; live temporal stability; GPU throughput; statistical superiority beyond tested synthetic cases; remote-sensing generalization; or calibrated uncertainty.

The prior draft report's confident numerical paragraphs should not be copied without the scope/qualification above. Some numbers in `eval_summary_ablation.json` contain NaN fields (`n=0`); keep them as unavailable rather than replacing them with zero.
