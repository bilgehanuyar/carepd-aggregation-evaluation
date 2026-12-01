# Reproducibility limitations and non-shared files

This public package lets anyone re-create, without clinical data:
- every number, table and figure of the manuscript that is computed from **aggregate** results;
- Figures 3, 4, 5 and S1;
- Tables 2–6 and S1–S6.

Re-computing the statistics themselves, or re-training the models, requires files that cannot be shared publicly. They are listed below together with how to obtain them. Bit-exact reproduction of a full re-run is **not guaranteed** (section C).

## A. Files not in the public package

| # | File(s) | Why not shared | Needed for | How to obtain |
|---|---|---|---|---|
| A1 | Raw CARE-PD data (`*.pkl`, canonicalized SMPL pickles) | Clinical data; CC BY-NC-ND 4.0; no redistribution | `full` | Download from Hugging Face `vida-adl/CARE-PD` / Borealis Dataverse doi:10.5683/SP3/TWIKMK under the licence. Check against `environment/study_runtime_2026-10-14/raw_data_sha256.csv`. |
| A2 | `data/features_labeled.parquet` (196 biomechanical features **with labels**) | Derived from licensed data and contains labels (ND licence) | `quick_private` (Z3); `full` (optional determinism check) | Regenerate with `src/v2/features_v2.py` from A1 (deterministic; maximum difference 0.0 in the study's clean-session test), or request from the authors (see E). |
| A3 | `data/magf_jm.npz` (MotionAGFormer-S joint-mean features with labels) | Derived from licensed data | `quick_private` (Z3); `full` without GPU | Re-extract on a GPU (`full`, section 5). Without a GPU, request from the authors. |
| A4 | `results/validated_v2/oof/*.npz` + `oof/index_v2.csv` (per-walk out-of-fold posteriors, walk index with clinical labels) | Per-walk predictions and labels | `quick_private` (Z1–Z4) | Regenerate with `full` (models are retrained, so values differ within seed variability; see C), or request from the authors. |
| A5 | `results/h4_pilot/base/*.npz`, `agg/*.npz` (H4 per-walk predictions) | Per-walk predictions | Re-analysis of H4 | Regenerate with `full` (H4 cells), or request. |
| A6 | Participant-level tables: Z1 `participant_deltas_*.csv`; Z2 `observed_participant_terms_*.csv`; Z1 `descriptives.csv` and Z2 `observed_homogeneous_reference.csv` (unmasked); `heterogeneity_v2.csv`; H4 `fold_rows*.csv` | Per-participant derived accuracies and label structure; some cells contain a single participant | Figures 1–2, Table 1, the Z4 bootstrap | Produced by `quick_private`. Masked versions (cells with fewer than 5 participants suppressed) are in `results_aggregate/`. |
| A7 | Z3 `predicted_labels_PRIVATE.npz` (per-walk decisions of operators M1–M7) | Per-walk predictions | Z4 | Produced by `quick_private` (Z3). |
| A8 | Figure 1 and Figure 2 image files | Participant-level points derived from clinical labels; compatibility with the ND licence is unresolved | — | Re-created by `quick_private`. The authors decide whether the figures appear in the published paper. |
| A9 | Walk-level fold assignment files (`03_splits` of the 2026-10-14 backup) | Walk-name → fold mappings | — | Not needed. Folds are regenerated deterministically by `subject_folds` / `loco_folds` from the data and seeds. |
| A10 | MotionAGFormer-S checkpoint, J_regressor, SMPL_NEUTRAL.pkl | Third-party assets with their own licences | `full` (feature extraction) | CARE-PD repository and `Pretrained_checkpoints.zip` (gdown id `1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp`); SMPL from smpl.is.tue.mpg.de. Expected md5 values are in `SEEDS_AND_CONFIG.md`. |
| A11 | Third-party code (CARE-PD repository; MoCha #1 `codabench`) | Not ours (MIT) | `quick_private` (Z3 imports the official post-processing functions); `full` | Cloned by the notebook at the pinned commits. If a repository disappears, Z3 falls back to the verbatim copies of the two functions inside `z3_replication.py`. This is recorded in `fidelity_checks.json`. |

**Location of the private files (authors only).** The private files live in the authors' Google Drive:
- `CARE_PD_Q1/data/`, `CARE_PD_Q1/results/...`;
- the earlier private archive `CARE_PD_Q1/Reproducibility_Backup/07_PRIVATE_*`, `06_results/`;
- `CARE_PD_Q1/Reproducibility_v2/PRIVATE_DO_NOT_SHARE/` (small participant-level files and the private manifest).

`PRIVATE_DO_NOT_SHARE/PRIVATE_INPUTS_MANIFEST.csv` lists every private input with its SHA-256. A copy obtained on request can be checked against it.

## B. What has and has not been tested

See `README_REPRODUCE.md`, section 6, for the test record. In short:
- `quick` and `quick_private` were run end to end in a fresh Colab kernel and passed; in `quick_private` the observed Z1–Z4 results were reproduced exactly (see C7 for the only exception).
- `full` was **not** run end to end during packaging.

## C. Known sources of non-bit-exact results in `full`

1. **Model checkpoints were never saved.** Only predictions were stored. Retraining reproduces the procedure; it does not guarantee identical weights.
   - Logistic regression and gradient boosting are expected to be very close on the same library versions.
   - The MotionAGFormer focal-loss head is sensitive to seed and epoch selection. The study reports seed spread (e.g. gradient boosting 0.449–0.638 in SUBJ5).
2. **GPU feature-extraction runtime was not recorded.** Re-extracted MotionAGFormer features may differ slightly. In the study, a CPU subset check gave relative difference ≤ 2.4 × 10⁻⁴ and cosine ≥ 0.9999998.
3. **Data revision was not pinned at download.** Use the checksums.
4. **Exploratory history.** The analyses were exploratory in origin (manuscript §3.8). Re-running the frozen scripts reproduces the published numbers; it does not turn them into confirmatory evidence.
5. **No hidden test data.** The MoCha hidden test set was never accessed, so nothing about it can be reproduced.
6. **Bootstrap floor.** Bootstrap p-values have a floor of 1/B (0.0005 for B = 2000; Holm floor 0.004 for 8 tests).
7. **Hash-seed-dependent intervals in one file.** In the semi-synthetic illustration (`z2_analysis.py`, Table S1, Figure S1), the participants of the bootstrap frame are ordered with `list(set(...))`. That order depends on Python's per-process hash seed (`PYTHONHASHSEED`).
   - The point estimates are exactly reproducible.
   - The bootstrap intervals (`*_lo`, `*_hi`) differ slightly between runs; the maximum difference observed in the packaging test was 0.008.
   - The original run's hash seed was not recorded, so the archived intervals cannot be reproduced bit-exactly.
   - All observed (non-synthetic) Z1–Z4 results do not depend on the hash seed and were reproduced exactly.
   - The analysis code was not changed after the fact.

## D. Licence of this package

- Code written for this study: MIT licence (`LICENSE`).
- Aggregate result tables and figures: CC BY 4.0 (`LICENSE-RESULTS.md`).
- The data remain under the CARE-PD licence.

## E. Requests for private files

Contact: Bilgehan Uyar, Department of Electrical and Electronics Engineering, Ege University (bilgehan.uyar@ege.edu.tr). Requests must comply with the CARE-PD licence (CC BY-NC-ND 4.0). Files containing labels or per-walk predictions are shared only with researchers who confirm that they have accepted the CARE-PD terms of use, for non-commercial research, and who agree not to redistribute them.
