# TerraVue Paper Evidence Package (W1–W7)

> **Scope & Authorship Note:** Preserves the author list from [TerraVue (1).pdf](file:///e:/GRID_GL/TerraVue%20(1).pdf) (Arpit Suman, Ashi Dubey, and Geetanjali Bhola, Department of Computer Science and Engineering, Faculty of Technology, University of Delhi). No paper submission or acceptance is claimed; all tables below report only executed runs from this repository.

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
| **TerraVue (This Work, Fixed M1–M4)** | Monocular RGB + relative DA-V2 + VPs/checkerboard $K$ + $n_r \ge 1$ sparse metric refs (+ optional $h_c$ & ground pixels) | Calibrated $K, R$ + metric depth $Z$ (m) + OpenGL 3D point cloud | None (frozen `Depth-Anything-V2-Small-hf`) | Orthogonal VPs, $1/Z = ar+b$, ground-plane intersection $Z = -d_0/(n^T K^{-1} p)$ | Implemented in `src/` & `research/` |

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
4. **Leftover drafting notes & unsupported confidence:**
   - **Page 37 Sec. XVI-C:** leftover TODO sentence *"Representative screenshots should be selected from actual execution of the application across indoor and outdoor scenes."*
   - **Page 37 Sec. XVII:** typo *"depth learned ,"*.
   - **Page 16 Table II:** `Reported confidence: 92%` is an uncalibrated UI heuristic and must be removed from quantitative claims (and replaced by calibrated uncertainty metrics NLL / $C_{95}$, which we found in R5 currently under-cover at $C_{95} = 23.9\%$ under naive $\sigma_r = 0.05$ propagation).

---

## W7 — Honest Negative Results & Limitations to Report

1. **Crossover in Geometry-Assisted Calibration (E5):** Ground-plane constraints dramatically improve ultra-sparse calibration ($n_r = 1$: unidentifiable $\to 1.408\text{ m}$ RMSE; $n_r = 2$: $2.608 \to 1.094\text{ m}$, $G_{\text{ref}} = +58.05\%$, $p = 0.0049$), **but hurt slightly at $n_r \ge 8$ ($G_{\text{ref}} = -15.8\%$ to $-8.1\%$, $p = 0.11$)** when floor-concentrated plane rays bias the global $(a, b)$ fit relative to well-distributed direct references.
2. **Automatic LSD+RANSAC Fragility (E1):** On controlled Manhattan scenes, automatic LSD+RANSAC failed in **37.5% (3/8)** of scenes and yielded `37.13%` mean $E_f$, vs **0% failure** for manual/oracle perspective lines—demonstrating why interactive line supervision remains necessary in complex/low-contrast scenes.
3. **Naive Uncertainty Under-Coverage (R5):** First-order analytical propagation with constant $\sigma_r = 0.05$ achieved only **$C_{95} = 23.9\%$** empirical coverage ($E_{\text{coverage}} = 0.711$, $\text{NLL} = 18.97$), because DA-V2 errors are dominated by spatially correlated bias rather than i.i.d. pixel noise.
4. **Sky / Zero-Disparity Clipping (M1/R4):** On `texture/input.jpg`, **32.90%** of pixels had `raw_r <= 1e-4` (with `min = -0.282`), breaking naive `1/r` depth proxies unless masked/modeled directly in inverse-depth space.
5. **External Dataset & Hardware Scope:** NYU Depth V2, KITTI, York Urban DB, NYU-VP, E6 metric models, E8 physical measurements, and R7 user study are implemented as runnable scripts/adapters and explicitly marked **Blocked / In progress** pending datasets, GPU/checkpoints, and human collection.

---

## Evidence-Backed LaTeX Table Fragments (Measured Runs Only)

### Table A: E3/E4/E5 Depth Calibration & Reference Efficiency (Controlled Rendered Suite + Real DA-V2 Small, $N=12$ scenes $\times 20$ trials)
```latex
\begin{tabular}{lcccccc}
\toprule
Method & $n_r=1$ & $n_r=2$ & $n_r=4$ & $n_r=8$ & $n_r=16$ & $n_r=32$ \\
\midrule
Scale-only (proxy $1/r$) & 10.170 & 7.833 & 5.818 & 4.153 & 3.397 & 3.120 \\
Affine (proxy $1/r$) & --- (100\% fail) & 5.650 & 3.016 & 1.710 & 1.212 & 1.047 \\
Inverse-depth ($1/Z=ar+b$) & --- (100\% fail) & 2.608 & 1.153 & \textbf{0.787} & \textbf{0.665} & \textbf{0.637} \\
Inv-depth + Ground plane & \textbf{1.408} & \textbf{1.094} & \textbf{1.019} & 0.911 & 0.753 & 0.688 \\
\midrule
$G_{\text{ref}}$ (\%) & N/A & \textbf{+58.1\%} ($p=0.0049$) & +11.6\% & $-$15.8\% & $-$13.2\% & $-$8.1\% \\
\bottomrule
\end{tabular}
```

### Table B: E9 CPU Latency & Throughput (`Depth-Anything-V2-Small-hf`, `inference_size=224`, 4 CPU threads, 3 warmup + 12 runs)
```latex
\begin{tabular}{lccccc}
\toprule
Resolution & Mean Inf. (ms) & Std (ms) & $P_{95}$ (ms) & Unique FPS & Peak RSS (MB) \\
\midrule
$320\times 240$ & 321.85 & 1.57 & 324.35 & 3.11 & 552.8 \\
$640\times 480$ & 333.27 & 10.93 & 355.71 & 3.00 & 556.8 \\
$1280\times 720$ & 467.14 & 17.32 & 497.99 & 2.14 & 605.4 \\
\bottomrule
\end{tabular}
```
