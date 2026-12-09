# R7 Interactive Tool User-Study Protocol and Consent Materials

**Status:** Blocked pending human participant recruitment (target $N = 5\text{–}10$ participants) and any required institutional ethics / IRB review.

## 1. Study Objectives
Evaluate usability, task completion time, geometric calibration accuracy, and qualitative feedback for the TerraVue interactive vanishing-point calibration and live 3D reconstruction tool (`GRID_GL.exe`).

## 2. Participant Eligibility & Sample Size
- Target $N = 5\text{–}10$ adult participants (mix of computer-vision/graphics researchers and non-expert users).
- Exclude project authors from timed accuracy trials.

## 3. Standardized Tasks (Counterbalanced Order)
1. **Task A (Vanishing-Point Calibration):** Load a standard indoor perspective photograph; select X, Y, and Z axes; draw $\ge 2$ perspective line segments per axis; run **Estimate from lines** until calibration is `VALID`. Record completion time (s), number of line edits, and resulting orthogonality residual (deg).
2. **Task B (3D Grid & Live Inspection):** Switch to **3D Grid** and **Live Reconstruction**, adjust focal length, toggle depth polarity, and export numeric depth CSV (`E`). Record task completion success/errors and time.
3. **Post-Task Questionnaire:** System Usability Scale (SUS, 10 items, 1–5 Likert) + open-ended feedback on workflow clarity, AU vs metres labeling, and calibration controls.

## 4. Informed Consent Template
> **Participant Consent Form — TerraVue Interactive Tool Evaluation**
> - **Purpose:** You are invited to evaluate an interactive 3D camera calibration and depth visualization software tool.
> - **Procedures:** You will complete two short interactive software tasks (~15 minutes total) and a brief usability questionnaire. Screen-recording or timing logs may be collected without capturing personal webcam faces unless separately consented.
> - **Voluntary Participation & Withdrawal:** Participation is completely voluntary; you may stop at any time without penalty.
> - **Privacy:** All logs will be anonymized using participant IDs (`P01..P10`). No personally identifiable images will be published.
> - **Contact:** Principal investigator / supervisor contact details to be inserted prior to ethics submission.

## 5. Planned Quantitative Metrics
- Task completion time (mean ± SD, median/IQR), calibration success rate, VP residual error vs reference annotations, SUS score (0–100).
