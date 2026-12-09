# TerraVue Paper Evidence Package (W1-W7)

> **Scope & provenance note:** The original manuscript and Antigravity master prompt were not present in the workspace; author, page, equation, citation, and drafting-note references below are unverified working notes, not edits to the paper. Earlier numeric fragments in this file are historical and superseded by [`PAPER_RESULTS.md`](PAPER_RESULTS.md), whose current synthetic rerun is bound to implementation commit `506962448374979ca21f0825867b25fc721e67a7`. No paper submission or acceptance is claimed.

---

## W1 — Verified Related-Work Comparison Table

| Method / System | Inputs & Supervision Required | Output Representation | Training / Fine-Tuning Needed | Geometric Constraints | Source |
|---|---|---|---|---|---|
| **MiDaS** | Monocular RGB | Affine-invariant inverse depth (up to scale & shift) | Multi-dataset supervised training | None at inference | Ranftl et al., TPAMI 2022 [6] |
| **Depth Anything / V2 (Relative)** | Monocular RGB | Relative inverse depth (disparity-like) | Large-scale synthetic + pseudo-labeled training | None at inference | Yang et al., CVPR 2024 [9], NeurIPS 2024 [10] |
| **ZoeDepth** | Monocular RGB + domain metric head | Metric depth (m) | Metric fine-tuning on NYU/KITTI | Learned metric bins | Bhat et al., arXiv 2023 [8] |
| **Depth Pro / UniDepth / Metric3D v2** | Monocular RGB (or canonical camera) | Metric depth / 3D point map (m) + optional $K$ | Large-scale metric multi-camera training | Learned camera priors / canonicalization | Lit. baselines (E6 blocked offline) |
| **Caprile & Torre / Criminisi et al.** | Perspective lines / orthogonal VPs + known reference heights | $K, R$ and single-view metrology | None (closed-form projective geometry) | Orthogonality, ground plane, cross-ratio | Caprile & Torre, IJCV 1990; Criminisi et al., IJCV 2000 [2] |
| **Depth2Elevation / RDAH-Net** | Aerial RGB (+ DEM/height supervision in training) | Absolute DSM / nDSM height (m) | Supervised aerial height fine-tuning | Cross-modal / scale modulation | Hong et al., TGRS 2025 [11]; Jiang et al., Remote Sens. 2026 [12] |
| **TerraVue (current implementation; physical validation pending)** | Monocular RGB + relative DA-V2 + selected camera intrinsics + sparse metric references (+ optional camera height/ground pixels) | Calibrated camera geometry and optional metric depth/point cloud when a valid fit is active | Frozen `Depth-Anything-V2-Small-hf` in the current workflow | VP calibration, inverse-depth fit, optional ground-plane constraints | Implemented/tested in `src/`; no physical validation |

---

## W2 — Testable Contribution Statement

> **Contribution Hypothesis:** Integrating frozen monocular relative inverse-depth predictions ($1/Z = a r + b$) with vanishing-point camera geometry ($K, R$) and independently measured ground-plane constraints ($h_c, \mathbf{n}$) reduces held-out metric-depth error and eliminates non-identifiability in the ultra-sparse physical reference regime ($n_r \in \{1, 2\}$), compared against sparse physical references alone at matched reference budgets—while explicitly characterizing the crossover regime ($n_r \ge 8$) where floor-concentrated plane constraints no longer improve over well-distributed direct references.

---

## W3 — Citation Audit & Verified Bibliography Fixes

1. **Missing textbook / classical citations to add in body text:**
   - **Vanishing-point camera calibration (Section IV-E/F/G):** Caprile, B., & Torre, V., *"Using vanishing points for camera calibration,"* *International Journal of Computer Vision*, vol. 4, no. 2, pp. 127–140, 1990.
   - **Depth accuracy metrics SILog & $\delta_k$ (Section XV-A, Eq. 316–318):** Eigen, D., Puhrsch, C., & Fergus, R., *"Depth map prediction from a single image using a multi-scale deep network,"* *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 27, 2014.
   - **Photogrammetry relief displacement & GSD (Section X-C/D, Eq. 221–246):** Wolf, P. R., Dewitt, B. A., & Wilkinson, B. E., *Elements of Photogrammetry with Applications in GIS*, 4th ed., McGraw-Hill, 2014.
2. **Uncited references in supplied draft (`TerraVue (1).pdf` p. 41):**
   - `[5]` J. Canny (1986) — listed in References, **uncited in body text** (either cite in line-extraction / edge discussion or remove).
   - `[7]` R. Ranftl, A. Bochkovskiy, and V. Koltun (DPT, ICCV 2021) — listed in References, **uncited in body text** (cite in Section V-A where DPT decoder is introduced!).
3. **Incomplete references in supplied draft (`TerraVue (1).pdf` p. 41):**
   - `[12]` Missing author list. **Verified full citation:** L. Jiang, F. Wang, N. Jiao, J. Zhu, Y. Xiang, and H. You, *"RDAH-Net: Bridging relative depth and absolute height for monocular height estimation in remote sensing,"* *Remote Sensing*, vol. 18, no. 7, Art. no. 1024, 2026, doi: `10.3390/rs18071024`.
   - `[14]` Incomplete bibliographic details (`et al.`, missing vol/issue/pages/year). **Verified full citation:** J. Zhang, H. Liu, K. Yang, X. Hu, R. Liu, and R. Stiefelhagen, *"CMX: Cross-Modal Fusion for RGB-X Semantic Segmentation with Transformers,"* *IEEE Transactions on Intelligent Transportation Systems*, vol. 24, no. 12, pp. 14679–14694, 2023, doi: `10.1109/TITS.2023.3300537`.

---

## W4 — Experimental Setup & Reproducibility

- **Commit SHA:** `bae99a65f0008f74e8cfaa7f5535a4294c3f7082` (plus Gate 1–4 research validation additions in `E:\GRID_GL`).
- **Hardware & OS:** Windows 11 (`10.0.26200-SP0`), Intel64 CPU (16 logical cores), 16.85 GB RAM, CPU-only PyTorch (`2.3.1+cpu`, CUDA unavailable).
- **Toolchain & Libraries:** CMake `4.5.0-rc3`, MinGW `g++` `6.3.0`, OpenGL 3.3, GLFW, GLAD, GLM; Python `3.12.6`, `transformers==4.46.3`, `numpy==1.26.4`, `opencv-python==4.10.0.84`, `scipy==1.14.0`, `pycairo==1.29.1`.
- **Checkpoints (offline local cache):**
  - `depth-anything/Depth-Anything-V2-Small-hf`, revision `5426e4f0f36572d16453bbda7a8389317b1bef99` (Apache-2.0), default `inference_size=224`.
  - `nvidia/segformer-b2-finetuned-ade-512-512`, revision `de01bae28967510f9ddd496c60a969357195400c` (for A7 semantic regularization).
- **Exact Reproducible Commands:**
  ```powershell
  cmake -S . -B build-research -G "MinGW Makefiles"
  cmake --build build-research
  ctest --test-dir build-research --output-on-failure -V
  .\.terravue-venv\Scripts\python.exe -m unittest discover -s tests -v
  .\.terravue-venv\Scripts\python.exe -m unittest discover -s research\tests -v
  .\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite m1
  .\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite calib
  .\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite depth
  .\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite ablation
  .\.terravue-venv\Scripts\python.exe research\scripts\eval_cli.py --suite bench
  ```

---

## W5 — Conference Page-Budget Consolidation Plan (41 Pages → 12–15 Pages, Max 15 Inclusive)

1. **Move to Appendix / Supplementary / Future Work (saves ~16–18 pages):**
   - Condense Section X (*Cross-Projection Extension to Remote Sensing*, pp. 23–29) and Section XI-C (*RGB-Height Fusion*) into a single 0.5-page Discussion / Future Work paragraph until GAMUS/DEM benchmarks (RS1–RS5) are run.
   - Move extended textbook derivations in Sections IV-A/C, VI-A/B/C/D (Eqs. 4–17, 52–118), IX-A/B/C (Eqs. 138–173), and XII-B/C to Appendix; retain only core equations (`11, 19, 26, 30, 32, 36, 44, 89, 177, 196`).
   - Trim Section XIX (*Potential Applications*, pp. 38–39, 14 subsections A–N) from 2 full pages to 3–4 focused domains (0.4 page).
   - Remove redundant restatements of scale ambiguity (appears in IV-B5, VI-B5, IX-A, XX-A) and prototype comparisons (merge Sections III-B/C and VIII-A/C/F).
2. **Target 14-page Conference Layout:**
   - Sec. 1 Intro & Related Work (2.0 pp) -> Sec. 2 Method: M1–M4 Geometry, Inverse-Depth & Ground Plane (3.0 pp) -> Sec. 3 System Architecture & Live Pipeline (1.5 pp) -> Sec. 4 Experiments E1–E10 & Ablations A1–A8 (5.0 pp) -> Sec. 5 Limitations, Negative Results & Conclusion (1.5 pp) -> References (1.0 pp). Total = **14 pages** ($\le 15$ inclusive).

---

## W6 — Audit of Errors & Inconsistencies in `TerraVue (1).pdf`

1. **Table I vs. Table IV FPS mismatch:**
   - **Page 16 Table I (`Run 2`):** reports Depth FPS = **`3.57`** alongside Latency = **`546` ms** ($1000/546 = 1.83\text{ FPS}$, inconsistent with `3.57`).
   - **Page 17 Table IV (`Obs. 2`):** reports Depth FPS = **`2.2`** for the exact same `546 ms` latency and `9.40 AU` center depth.
   - **Page 41 Conclusion:** cites `1.9 to 3.571 FPS`, whereas **pp. 15 & 17 prose** cite `1.9 to 2.2 FPS`.
   - **Root cause (confirmed in `terravue_scaled_depth.csv`):** `depth_worker.py` computes rolling-mean `fps` over 20 frames while displaying instantaneous `inference_ms`, and `main.cpp` logged `11,869` CSV rows where **68.28% (`8,104` rows)** were duplicated stale predictions!
2. **Duplicated figures:**
   - **Fig. 10 (p. 16)** and **Fig. 17 (p. 37)** are identical screenshots of the TerraVue V1 web UI.
   - **Fig. 11 (p. 17)** and **Fig. 16 (p. 37)** are identical screenshots of the TerraVue V2 live indoor bottle/chessboard scene.
3. **Incorrect figure cross-reference:**
   - **Page 37 Sec. XVI-C** states *"Figs.15 and Fig.16 illustrate representative qualitative reconstruction results..."*, whereas **Fig. 15** is the CTest terminal screenshot.
4. **Drafting notes and confidence:** The previously listed page/section errors and `Reported confidence: 92%` could not be checked because the manuscript was unavailable. The current R5 synthetic rerun reports empirical $C_{95}=19.56\%$ for a nominal 95% interval (NLL `48.451`; coverage error `0.754`); do not characterize this as calibrated uncertainty.

---

## W7 — Honest Negative Results & Limitations to Report

1. **Geometry-assisted calibration (E5):** On the current synthetic rerun, ground-plane assistance changed RMSE from `4.090` to `1.656 m` at $n_r=2$ (`G_ref=+59.53%`, $p=0.00098$), from `2.588` to `1.599 m` at $n_r=4$ (`+38.23%`, $p=0.0210`), and from `1.765` to `1.504 m` at $n_r=8` (`+14.77%`, $p=0.0122`). The gain fell to `+0.38%` at 16 references and reversed at 32 (`-4.47%`; no p-value reported). This synthetic crossover needs real-data validation.
2. **Automatic LSD+RANSAC Fragility (E1):** On controlled Manhattan scenes, automatic LSD+RANSAC failed in **37.5% (3/8)** of scenes and yielded `37.13%` mean $E_f$, vs **0% failure** for manual/oracle perspective lines—demonstrating why interactive line supervision remains necessary in complex/low-contrast scenes.
3. **Naive Uncertainty Under-Coverage (R5):** First-order analytical propagation with constant $\sigma_r = 0.05$ achieved only **$C_{95}=19.56\%$** empirical coverage (`E_coverage=0.754`, `NLL=48.451`) in the current synthetic rerun. This is a negative under-coverage result; its cause has not been established by the reported experiment.
4. **Sky / Zero-Disparity Clipping (M1/R4):** On `texture/input.jpg`, **32.90%** of pixels had `raw_r <= 1e-4` (with `min = -0.282`), breaking naive `1/r` depth proxies unless masked/modeled directly in inverse-depth space.
5. **External Dataset & Hardware Scope:** NYU Depth V2, KITTI, York Urban DB, NYU-VP, E6 model comparisons, E8 physical measurements, and R7 user study have not been run. Dataset staging guidance and evaluation utilities exist, but the adapters do not replace official-format dataset preparation; no external benchmark results are available.

---

## Evidence-Backed LaTeX Table Fragments (Measured Runs Only)

### Table A: E3/E4/E5 Depth Calibration & Reference Efficiency (12 synthetic rendered scenes, 20 trials per budget)
```latex
\begin{tabular}{lcccccc}
\toprule
Method & $n_r=1$ & $n_r=2$ & $n_r=4$ & $n_r=8$ & $n_r=16$ & $n_r=32$ \\
\midrule
Scale-only & 11.405 & 8.661 & 6.340 & 4.642 & 3.791 & 3.569 \\
Affine & --- (unidentifiable) & 7.983 & 4.217 & 2.311 & 1.668 & 1.571 \\
Inverse-depth ($1/Z=ar+b$) & --- (unidentifiable) & 4.090 & 2.588 & \textbf{1.765} & \textbf{1.457} & \textbf{1.400} \\
Inv-depth + Ground plane & 1.735 & \textbf{1.656} & \textbf{1.599} & \textbf{1.504} & \textbf{1.452} & 1.463 \\
\midrule
$G_{\text{ref}}$ (\%) & N/A & \textbf{+59.53\%} ($p=0.00098$) & \textbf{+38.23\%} ($p=0.0210$) & \textbf{+14.77\%} ($p=0.0122$) & +0.38\% & $-$4.47\% \\
\bottomrule
\end{tabular}
```

### Table B: E9 CPU Latency & Throughput (`Depth-Anything-V2-Small-hf`, `inference_size=224`, 4 CPU threads, 3 warmup + 12 runs)
```latex
\begin{tabular}{lccccc}
\toprule
Resolution & Mean Inf. (ms) & Std (ms) & $P_{95}$ (ms) & Unique FPS & Peak RSS (MB) \\
\midrule
$320\times 240$ & 174.13 & 17.25 & 200.55 & 5.74 & 565.4 \\
$640\times 480$ & 175.20 & 10.61 & 196.03 & 5.71 & 569.4 \\
$1280\times 720$ & 267.69 & 36.17 & 338.20 & 3.74 & 619.2 \\
\bottomrule
\end{tabular}
```
