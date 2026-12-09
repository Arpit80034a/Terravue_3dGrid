# TerraVue Results: Evidence and Publication Limits

Evidence refreshed from the complete synthetic suite rerun against implementation commit `506962448374979ca21f0825867b25fc721e67a7`. The provenance record is [`manifest_all.json`](../manifests/manifest_all.json), and the combined output is [`eval_summary_all.json`](../results/eval_summary_all.json). These results are synthetic or host-specific; no NYU, KITTI, York Urban, NYU-VP, GPU, physical-measurement, or participant experiment was run.

## Results with current provenance

### M1 raw-depth convention

The Depth Anything V2 Small output had mean Pearson correlation `corr(r, 1/Z)=+0.7419` and `corr(r, Z)=-0.7405` across four synthetic rooms. For `texture/input.jpg`, the raw prediction ranged from `-0.2818` to `2.6759`, with `32.90%` zero/nonpositive values and an inference time of `258.33 ms`. This supports a disparity-like polarity warning and the need to reject invalid inverse-depth inputs; it is not metric-depth accuracy. The four-room result is a synthetic convention check, not a held-out benchmark.

### E1-E2 camera calibration

- **E1, synthetic only:** Eight scenes. Manual/oracle lines succeeded in 8/8, with mean focal error `1.56e-11%`, principal-point error `2.37e-10 px`, rotation error `2.13e-7 deg`, and runtime `0.83 ms`. Automatic LSD/RANSAC succeeded in 5/8 (37.5% failure); among successes mean focal error was `37.13%`, principal-point error `538.32 px`, and rotation error `10.82 deg`. The oracle is an upper bound, not a deployable method. York Urban and NYU-VP were not available.
- **E2, synthetic noise sweep:** 100 trials for each noise level and regime. At `5 px`, well-conditioned rotation error was `1.831 deg` with 0% rejection; near-degenerate rotation error was `7.635 deg` with 39% rejection; the infinite-VP-prior regime had `2.846 deg` error with 0% rejection. This does not establish real-scene accuracy.

### E3-E5 and E7 depth/reference pilots

The current evaluation uses 12 rendered Manhattan rooms, real Depth Anything V2 Small inference, and 20 trials per reference budget and scene. Held-out rendered pixels are not NYU/KITTI test pixels.

- **E3 at 8 references:** scale-only RMSE `4.642 m`; affine RMSE `2.311 m` (AbsRel `0.276`); inverse-depth RMSE `1.765 m` (AbsRel `0.192`). Synthetic only.
- **E4 inverse-depth RMSE sweep:** `n=2: 4.090 m`, `4: 2.588 m`, `8: 1.765 m`, `16: 1.457 m`, `32: 1.400 m`. A one-reference inverse-depth model is unidentifiable. The required `n*` at the `0.5 m` threshold and `S_ref` are `NA`; the efficiency task is not complete.
- **E5 ground-plane comparison:** at `n=2`, RMSE changed `4.090 -> 1.656 m` (`G_ref=+59.53%`, paired Wilcoxon `p=0.00098` across 12 scenes); at `n=4`, `2.588 -> 1.599 m` (`+38.23%`, `p=0.0210`); at `n=8`, `1.765 -> 1.504 m` (`+14.77%`, `p=0.0122`); at `n=16`, `1.457 -> 1.452 m` (`+0.38%`); at `n=32`, geometry was worse (`1.400 -> 1.463 m`, `-4.47%`). No paired significance value is reported for `n=16` or `n=32`. This is a controlled synthetic finding, not evidence for a real deployment; adaptive constraint weighting still needs a separate validation protocol.
- **E7 dense oracle mean RMSE:** median-scaling proxy `11.828 m`, dense scale `3.482 m`, dense affine `1.495 m`, dense inverse-depth `1.323 m`. These are oracle bounds that use dense held-out information, not inference-time performance.
- **Unavailable:** NYU Depth V2, KITTI, and real external-model comparisons.

### E6 ZoeDepth/model comparison

ZoeDepth support was added to the worker/evaluation workflow, and the installed Transformers package exposes the model class. No ZoeDepth checkpoint was downloaded or evaluated; no common real-data run exists. Therefore, E6 has no comparative result. The Colab notebook and dataset runbook are execution aids, not experimental evidence.

### E8-E10 physical validation and runtime

- **E8:** No physical measurement results. The capture/annotation utility and collection protocol exist, but no measured scenes were collected.
- **E9 CPU only:** Mean inference latency was `174.13 ms` at 320x240 (`5.74` unique FPS, peak RSS `565.4 MB`), `175.20 ms` at 640x480 (`5.71` FPS, `569.4 MB`), and `267.69 ms` at 1280x720 (`3.74` FPS, `619.2 MB`). These are host-specific CPU inference/replay measurements, not live capture-to-render latency. CUDA was unavailable; the manifest does not supply enough named-hardware detail for a general performance claim.
- **E10 replay pilot:** 25 unique static-image replay inferences. Mean `E_t` was `0.03984 AU` for legacy-percentile, `0.01396` raw units for raw mode, `0.03123 AU` fixed-reference, and `0.00925 AU` smoothed. Center sigma/CV were zero by construction. The old CSV forensic estimate of duplicated rows was 68.28%; it is not a physical recording. The required 1-2 minute webcam sequence remains uncollected.

### A1-A8 and R1/R2/R4/R5

- **A1-A3, 12 synthetic scenes:** A1 default intrinsics `CD^2=160.745`, `F@0.25=0.171`; A2 independently set intrinsics and A3 VP-derived intrinsics each `CD^2=158.252`, `F@0.25=0.189`. RMSE and AbsRel are unavailable (`n=0`); these point-cloud metrics do not establish metric accuracy.
- **A4-A8, synthetic:** A4 one-reference scale RMSE `8.358 m` (AbsRel `0.841`); A5 four-reference inverse-depth RMSE `1.684 m` (AbsRel `0.200`, 11/12 valid); A6 ground-plane RMSE `1.687 m`; A7 semantic regularization RMSE `1.685 m`; A8 uncertainty configuration RMSE `1.687 m`. A5 remains inverse-depth, not the originally requested affine configuration. All require real RGB-D validation.
- **R1, synthetic point cloud:** `CD^2=2.496` (95% CI `1.482-3.547`) and `F@0.25=0.218` (95% CI `0.155-0.290`) over 12 scenes. No real RGB-D point cloud was evaluated.
- **R2, synthetic focal perturbation:** At `-30%` focal length, horizontal-span error was `41.79%` and wall-floor angle error `2.04 deg`; at `+30%`, `22.31%` and `0.84 deg`.
- **R4 failure cases:** Low-texture sky produced insufficient LSD segments; a 38-degree tilted horizon produced ground-plane-constrained RMSE `1.467 m`; an outdoor image had a zero-disparity fraction of `32.92%`. Glass/reflective cases were not measured.
- **R5, synthetic uncertainty:** NLL `48.451`, empirical 95% coverage `C95=19.56%`, coverage error `E_coverage=0.754` (75.44 percentage points from nominal 95%). This is a negative under-coverage result, not calibrated uncertainty.

## Publication use

Only the following may be considered for a manuscript after clear synthetic/host-specific labels and protocol disclosure:

1. E2 synthetic robustness and rejection curves.
2. E1 synthetic oracle-versus-automatic failure analysis, with the oracle explicitly labeled as an upper bound.
3. E3-E5/E7 rendered-scene results, including the E5 gain diminishing and reversing at high reference count and the E4 `n*`/`S_ref` gaps.
4. A1-A8/R1/R2/R5 synthetic analyses, disclosing A1-A3 missing RMSE/AbsRel, A5's inverse-depth configuration, and R5 under-coverage.
5. E9 local CPU inference figures only if named hardware and software protocol are added; no live end-to-end rate is measured.
6. Raw polarity/clipping statistics as an example, never as depth-ground-truth validation.

These results do **not** support claims of superiority on NYU/KITTI, York/NYU-VP calibration accuracy, physical distance accuracy, live temporal stability, GPU throughput, remote-sensing generalization, or calibrated uncertainty. The original paper and Antigravity master prompt were unavailable, so no manuscript claim or equation has been validated against them.
