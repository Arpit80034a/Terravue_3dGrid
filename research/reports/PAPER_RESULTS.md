# TerraVue Quantitative Validation Results (`PAPER_RESULTS.md`)

> **Strict Provenance Notice:** All numbers below come exclusively from executed runs in this session. Synthetic/controlled-scene pilots using real `Depth-Anything-V2-Small-hf` and `SegFormer-b2` inference are labeled **`[Synthetic Rendered + Real Model]`**; real-image/log audits are labeled **`[Real Data]`**; unrun external benchmarks are explicitly marked **`[Blocked]`**.

---

## 1. M1 Raw Model Convention Verification `[Synthetic Rendered + Real Model]` & `[Real Data]`
Artifact: [m1_convention_verification.json](file:///e:/GRID_GL/research/results/m1_convention_verification.json)
- **4 controlled Manhattan rooms (320×240):** Pearson correlation between raw DA-V2 Small output $r$ and $1/Z$ is **$+0.9324$**; correlation with $Z$ is **$-0.9535$**, confirming inverse-depth/disparity polarity.
- **`texture/input.jpg` (640×480) `[Real Data]`:** `min = -0.2818`, `max = 2.6759`, `mean = 0.9432`, `P2 = 0.0`, `P98 = 2.5039`, `zero_or_neg_fraction = 32.90%`, single-frame CPU latency `406.14 ms`. Because sky/distant regions clip at $\le 0$, naive `1/r` fails on 32.9% of pixels unless masked, whereas $1/Z = ar + b$ remains valid wherever $ar + b > \epsilon_{\text{inv}}$.

---

## 2. E1 & E2 — Vanishing-Point Calibration & Noise Robustness `[Synthetic]`
Artifacts: [e1_synthetic_per_scene.csv](file:///e:/GRID_GL/research/results/e1_synthetic_per_scene.csv), [e2_noise_robustness.csv](file:///e:/GRID_GL/research/results/e2_noise_robustness.csv), [e2_rotation_error_vs_noise.png](file:///e:/GRID_GL/research/figures/e2_rotation_error_vs_noise.png), [e2_rejection_rate_vs_noise.png](file:///e:/GRID_GL/research/figures/e2_rejection_rate_vs_noise.png)

- **E1 (8 synthetic scenes: 5 finite, 3 infinite VP):**
  - `manual_oracle_lines`: **8/8 (0% fail)**, $E_f = 1.56 \times 10^{-11}\%$, $E_c = 2.37 \times 10^{-10}\text{ px}$, $E_R = 2.13 \times 10^{-7}\text{ deg}$, $E_{\text{angle}} = 2.78 \times 10^{-7}\text{ deg}$, runtime `2.48 ms`.
  - `auto_lsd_ransac`: **5/8 (37.5% fail)**, $E_f = 37.13\%$, $E_c = 538.32\text{ px}$, $E_R = 10.82^\circ$, $E_{\text{angle}} = 8.56^\circ$, runtime `191.81 ms`.
  - York Urban DB & NYU-VP: **`[Blocked]`** (datasets not present locally; adapters ready in `dataset_adapters.py`).
- **E2 (100 trials per $\sigma \in \{0, 0.5, 1, 2, 3, 5\}$ px):**
  - Well-conditioned finite: 0% rejection; $E_R$ grows from $0.000^\circ \to 0.203^\circ \to 0.373^\circ \to 0.744^\circ \to 1.131^\circ \to 1.831^\circ$ ($E_f \le 4.56\%$).
  - Near-degenerate: rejection rate $0\% \to 2\% \to 9\% \to 21\% \to 32\% \to 39\%$; $E_R$ reaches $7.635^\circ$ and $E_f$ reaches $74.56\%$ at $\sigma = 5\text{ px}$.
  - Infinite VP + prior: 0% rejection; $E_R$ remains $\le 2.846^\circ$ at $\sigma = 5\text{ px}$.

---

## 3. E3, E4, E5 & E7 — Metric Depth Calibration & Reference Efficiency `[Synthetic Rendered + Real Model Pilot]`
Artifacts: [e3_e4_e5_summary_synthetic_rendered.csv](file:///e:/GRID_GL/research/results/e3_e4_e5_summary_synthetic_rendered.csv), [e7_oracle_synthetic_rendered.csv](file:///e:/GRID_GL/research/results/e7_oracle_synthetic_rendered.csv), [e4_e5_rmse_vs_budget_synthetic.png](file:///e:/GRID_GL/research/figures/e4_e5_rmse_vs_budget_synthetic.png)

- **12 controlled rendered Manhattan rooms (real DA-V2 Small predictions, 20 trials/budget/scene, 400 held-out pixels/scene):**
  - **E3 ($n_r=8$):** `scale_only` RMSE `4.153 m` (AbsRel `0.571`, $\delta_1=0.167$); `affine` RMSE `1.710 m` (AbsRel `0.195`, $\delta_1=0.742$); **`inverse_depth` RMSE `0.787 m` (AbsRel `0.096`, $\delta_1=0.914$, SILog `11.99`)**.
  - **E4/E5:** At $n_r=1$, `inverse_depth` is **100% unidentifiable** while `geom_known_plane_invdepth` succeeds in **99.2%** of trials (`1.408 m` RMSE). At $n_r=2$, geometry improves RMSE from `2.608 m` to `1.094 m` (**$G_{\text{ref}} = +58.05\%$**, paired Wilcoxon **$p = 0.0049$**). At $n_r=4$, `1.153 -> 1.019 m` ($+11.61\%$, $p=0.850$). At $n_r \in \{8, 16, 32\}$, floor-concentrated geometry slightly degrades global fit (`-15.84%`, `-13.24%`, `-8.12%`).
  - **E7 Oracles (dense alignment on test mask):** `median_scaling_proxy` RMSE `11.488 m`, `oracle_dense_scale` `3.050 m`, `oracle_dense_affine` `0.997 m`, `oracle_dense_invdepth` `0.582 m`.
  - **NYU Depth V2 / KITTI / E6 Metric Models:** **`[Blocked]`** (datasets & external metric weights unavailable in offline CPU environment).

---

## 4. E9 & E10 — Latency & Temporal Stability `[Real Model]` + `[Real Data Audit]`
Artifacts: [e9_latency_summary.csv](file:///e:/GRID_GL/research/results/e9_latency_summary.csv), [e9_latency_raw_timestamps.csv](file:///e:/GRID_GL/research/results/e9_latency_raw_timestamps.csv), [e10_temporal_stability_pilot.csv](file:///e:/GRID_GL/research/results/e10_temporal_stability_pilot.csv)

- **E9 CPU Benchmark (12 runs + 3 warmup, `inference_size=224`, 4 threads):**
  - `320x240`: `321.85 ± 1.57 ms` (p95 `324.35 ms`), **3.11 unique FPS**, `552.8 MB` RSS.
  - `640x480`: `333.27 ± 10.93 ms` (p95 `355.71 ms`), **3.00 unique FPS**, `556.8 MB` RSS.
  - `1280x720`: `467.14 ± 17.32 ms` (p95 `497.99 ms`), **2.14 unique FPS**, `605.4 MB` RSS.
  - GPU benchmark: **`[Blocked]`** (no CUDA GPU).
- **E10 Replay Pilot (25 unique inferences on static `input.jpg` + 2 DN shot noise):**
  - Mean frame-to-frame difference $E_t$: `legacy_percentile = 0.0398 AU` $\to$ `fixed_reference = 0.0312 AU` $\to$ **`smoothed = 0.00925 AU` (-76.8%)**.
  - **Forensic Audit of baseline [terravue_scaled_depth.csv](file:///e:/GRID_GL/terravue_scaled_depth.csv) `[Real Data]`:** Out of `11,869` valid rows, only `3,765` were unique model inferences (**`68.28%` were duplicated stale frames**).

---

## 5. A1–A8 Ablations & R1–R6 Additional Validation `[Synthetic Rendered + Real Models]`
Artifacts: [a1_a8_ablations_synthetic_rendered.csv](file:///e:/GRID_GL/research/results/a1_a8_ablations_synthetic_rendered.csv), [r2_focal_sensitivity.csv](file:///e:/GRID_GL/research/results/r2_focal_sensitivity.csv), [r5_uncertainty_validation.csv](file:///e:/GRID_GL/research/results/r5_uncertainty_validation.csv)

- **A1 vs A2/A3 (intrinsic $K$ effect under oracle median scaling):** $\text{CD}^2$ improves `161.19 -> 158.78`, $F@0.25$ improves `0.178 -> 0.194`.
- **A4–A7:** `A4_1ref_scale` (`7.915 m`) $\to$ `A5_4ref_invdepth` (`1.212 m`, $F@0.25 = 0.464$) $\to$ `A6_ground_plane` (`1.287 m`, $\text{CD}^2 = 2.567$) $\to$ `A7_sem_reg` (`1.286 m` with `SegFormer-b2`).
- **R2 (Focal perturbation $\pm 10, 20, 30\%$):** Horizontal span error reaches `41.79%` at `-30%` and `22.31%` at `+30%`; wall-floor dihedral error reaches `2.04 deg` at `-30%`.
- **R4 (Failure examples saved under `research/results/failure_examples/`):** Low-texture uniform sky (`Insufficient LSD segments`), 38° tilted horizon with upright plane prior (`RMSE = 4.742 m`), and real `input.jpg` sky zero-disparity clipping (`32.92%` zero pixels).
- **R5 (Uncertainty validation):** Naive $\sigma_r = 0.05$ analytical propagation gives $C_{95} = 23.85\%$, $E_{\text{coverage}} = 0.711$, $\text{NLL} = 18.97$ (under-calibrated; requires empirical residual calibration).
