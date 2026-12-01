# Seeds, protocols and fixed configuration

All values below are read from the archived code (`code/original/`). None was tuned on test folds.

## Evaluation protocols
| Protocol | Definition | Seeds |
|---|---|---|
| SUBJ5 | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`, grouped by participant (`uid`), stratified by cohort × participant modal label (`src/v2/common_v2.py: subject_folds`) | 0–4 (bio_LR: 0–2) |
| LOCO | leave-one-cohort-out over 3DGait, BMCLab, PD-GaM, T-SDU-PD (`loco_folds`) | deterministic; MotionAGFormer head seeds 0–4 |
| Inner selection | participant-grouped inner CV inside each outer training fold (inner 3-fold / inner-LOCO); scaler fitted on inner-training data only | — |

Analysis sample: 2,951 walks, 110 participants. Two `Trimmed_*` BMCLab walks are excluded, as in the official reader.

## Analysis seeds and resampling
| Step | Script | Seed | Resamples |
|---|---|---|---|
| Z1 confounder analysis | `analysis/Z1_confounder_analysis/z1_analysis.py` | 20261014 | B = 2000 (cohort-stratified participant bootstrap); permutation test |
| Z1 post-hoc (3DGait excluded) | `z1_posthoc_exploratory.py` | 20261014 | B = 2000 |
| Z2 ceiling decomposition | `analysis/Z2_ceiling_analysis/z2_analysis.py` | 20261014 | B = 2000; sign-flip 5000; synthetic doses 0/.25/.5/.75/1 × 20 repetitions |
| Z3 post-processing re-implementation | `analysis/Z3_replication/z3_replication.py` | 20261014 | B = 1000 (Z3 contrasts); seeds 0–4 averaged within replicate |
| Z4 unified inference | `analysis/Z4_synthesis/z4_unified.py` | 20261015 | B = 2000; Holm over 8 primary tests; BH over 12 secondary tests |
| H4 adaptive aggregation | `src/h4/*.py` | as in `analysis_plans/h4_pilot/H4_protocol.md` | B = 1000 for the main cells (400 for subgroup/cohort tables) |

## Frozen analysis plans
`analysis_plans/*/PLAN_FREEZE.txt` stores the SHA-256 hash and UTC time at which each plan was frozen. Each script refuses to run if the plan's hash differs.

| Plan | SHA-256 |
|---|---|
| Z1 | 95671abf…e01621 |
| Z2 | 879029e2…95ae4b8 |
| Z3 | a5370fc2…231bad249 |

The plans were frozen internally **after** exploratory analyses of the same data. They were not publicly pre-registered (manuscript §3.8).

## MoCha #1 post-processing (Z3), imported from the official code
Repository `jlshen025/codabench`, directory `mocha/code`, commit `a3c7ad5d226e09e9151d7ba59ce765e37315a91a`. Settings from `config.json`:
- `tau = 0.5`
- `subj_smooth = 1.0`
- `center_lam = 0.9`
- `nbr_smooth = 0.4`
- `nbr_k = 5`
- `_MIN_FOR_ADJUST = 8`

The classification head is an approximation: retrained per outer fold, no feature augmentation, participant-grouped epoch selection.

## Third-party versions
- CARE-PD code: commit `9bc22b0258b15369cd8b62f2de20c70b3754349f`.
- CARE-PD HF dataset revision at archiving: `d53fe929aaacbd6822bcad5ef2b1d215401800b7`. It was not pinned at download time.
- MotionAGFormer-S checkpoint md5: `2c0d06b6a60610f080661c46c6f5f231`.
- J_regressor md5: `57176924f79106f64dcafd64d4a1df6d`.

## Threads
`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1` (2 vCPU Colab runtime).
