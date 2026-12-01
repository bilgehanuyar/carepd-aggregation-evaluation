# CARE-PD manuscript v1 — reproducibility package (`CARE_PD_Reproducibility_v2_public`)

This is the code and aggregate-result package for the manuscript *Subject-level posterior aggregation in multi-site Parkinsonian gait severity benchmarks: its cost is associated with within-participant label heterogeneity*.

It contains:
- all source code of the study;
- the frozen analysis plans;
- seeds and configuration;
- aggregate result files;
- the manuscript tables and figures;
- a Colab notebook that re-creates and checks them.

It contains **no clinical data, no labels and no per-walk or per-participant predictions** (file-by-file audit: `PUBLIC_ARCHIVE_AUDIT.csv`).

This package supersedes the shareable part of the 14 October 2026 archive (`CARE_PD_Reproducibility.zip`). That archive did not yet contain the Z3 replication, the Z4 unified inference or the manuscript figure code. The older archive was **not** modified or rebuilt.

## 1. Quick start (Google Colab)

1. Upload `CARE_PD_Reproducibility_v2_public.zip` to `/content/` in a new Colab session. You can also unzip it anywhere and set `PKG`.
2. Open `CARE_PD_Reproducibility_v2_public/CARE_PD_Reproduce.ipynb`.
3. Keep `MODE = 'quick'` and choose *Runtime → Run all*.

The notebook verifies the SHA-256 of every package file. It then re-creates Tables 2–6 / S1–S4 and Figures 3, 4, 5 and S1 from the aggregate results and compares them with the archived manuscript versions. Finally it checks the numbers quoted in the manuscript. The run stops with an error if anything differs.

## 2. Modes

| Mode | Input | Output | Expectation |
|---|---|---|---|
| `quick` | this package only | value checks, regenerated tables and figures, comparisons | exact agreement |
| `quick_private` | + private inputs (labels, out-of-fold predictions, features; see `REPRODUCIBILITY_LIMITATIONS.md`) | Z1–Z4 re-computed with the original seeds and bootstrap sizes; all tables and figures incl. Figures 1–2 and Table 1 | exact agreement with the stored results |
| `full` | + CARE-PD download, third-party code and checkpoint, preferably a GPU | data → features → baselines → MotionAGFormer features and heads → H4 → Z1–Z4 → tables and figures | close but **not** bit-exact agreement (model checkpoints and the GPU environment were not archived) |

## 3. Folder structure

| Path | Contents |
|---|---|
| `CARE_PD_Reproduce.ipynb` | Reproduction notebook (no stored outputs) |
| `code/original/` | Byte-identical copies of the study code: v1 (`src/*.py`), validated v2 (`src/v2/`), H4 (`src/h4/`), Z1–Z4 analysis scripts (`analysis/`), manuscript figure/table script (`manuscript/make_figs.py`), project notebooks, scripts that built the 2026-10-14 archive |
| `code/portable/` | The same code with one mechanical change: the hard-coded project root is replaced by the environment variable `CAREPD_ROOT` (`code/PATCHES.md` lists every changed line). Portable scripts refuse to run without `CAREPD_ROOT`, so they cannot overwrite an existing project. |
| `code/repro_quick.py`, `code/repro_pipeline.py` | Helpers written for this package: value checks, comparisons, sandbox runner |
| `analysis_plans/` | Frozen Z1, Z2, Z3 plans with `PLAN_FREEZE.txt` (SHA-256 and time); H4 protocol |
| `configs/` | Feature-set definitions |
| `results_aggregate/` | Aggregate results of validated_v2, H4, Z1, Z2, Z3 and Z4 (CSV/JSON/run logs). Three files are given as `_public_masked` versions: cells with fewer than 5 participants are suppressed. `audit_checks_v1.json` is given as `audit_checks_v1_public_redacted.json`: two walk-level entries (participant ID + medication state) are replaced by counts. |
| `manuscript/tables/`, `manuscript/figures/` | Manuscript tables (CSV) and Figures 3, 4, 5, S1 (PNG 300 dpi + PDF). Figures 1–2 are private (`REPRODUCIBILITY_LIMITATIONS.md`, A8). |
| `environment/` | Study runtime (pip freeze, environment info, third-party provenance, raw-data checksums); test runtime of 2026-10-15 |
| `test_reports/` | Outputs of the public `quick` test run and the rounding errata (section 6). The executed `quick_private` notebook is not public because it displays private-input outputs. |
| `requirements.txt`, `SEEDS_AND_CONFIG.md`, `REPRODUCIBILITY_LIMITATIONS.md` | Environment pins, seeds and protocols, limitations and non-shared files |
| `SHA256SUMS.txt`, `PUBLIC_ARCHIVE_AUDIT.csv` | Integrity list and file-by-file privacy/licence audit |

## 4. Pipeline (what produced which result)

| Step | Script(s) | Output (study) | Paper |
|---|---|---|---|
| Data audit, annotation units | `src/v2/audit_v2.py`, `audit_checks.py`, `session_verify_v2.py` | `validated_v2/session_verification_v2.csv`, `audit_checks_v1.json` | §3.1, Table 1 |
| Biomechanical features | `src/v2/features_v2.py` (→ `src/features.py`) | features parquet (private) | §3.2 |
| Baselines (speed_LR, bio_LR, bio_HGB) | `src/v2/baselines_v2.py` | out-of-fold predictions (private); `experiment_results_v2_baselines.csv` | Table 2 |
| MotionAGFormer-S features + heads | Shen `extract_feats.py` via `src/v2/magf_extract_check.py`; `src/v2/magf_v2.py` | `magf_jm.npz` (private); `experiment_results_v2_magf.csv` | Table 2 |
| Aggregation re-analysis | `src/v2/agg_v2.py`, `summary_v2.py` | `aggregation_*`, `summary_v2.csv` | §3.8, Table 2 |
| H4 adaptive aggregation | `src/h4/h4_base.py`, `h4_agg.py`, `h4_stats.py`, `h4_summary.py` | `h4_pilot/*` | §4.6, Table 6 |
| Z1 heterogeneity × aggregation | `analysis/Z1_confounder_analysis/z1_analysis.py`, `z1_posthoc_exploratory.py` | `Z1_confounder_analysis/*` | §4.2, Tables S5–S6, Fig. 2 |
| Z2 ceiling/alignment decomposition | `analysis/Z2_ceiling_analysis/z2_analysis.py` | `Z2_ceiling_analysis/*` | §4.3, Table 4, Fig. 3, Fig. S1 |
| Z3 MoCha #1 post-processing | `analysis/Z3_replication/z3_replication.py` (+ official `run.py` at commit a3c7ad5d) | `Z3_replication/*` | §4.4, Table 5, Fig. 4 |
| Z4 unified inference | `analysis/Z4_synthesis/z4_unified.py` | `Z4_synthesis/*` | §4.5, Table 3, Fig. 5 |
| Tables and figures | `manuscript/make_figs.py` | `manuscript/tables`, `manuscript/figures` | all |

## 5. Environment, seeds, integrity

- **Environment.** Python 3.13 on a Google Colab CPU runtime (2 vCPU). Package pins are in `requirements.txt`; full lists are in `environment/`.
  - The 2026-10-15 test runtime had the same versions of numpy, pandas, scipy, scikit-learn, matplotlib, pyarrow and torch as the study runtime.
- **Seeds, folds, bootstrap sizes and frozen plan hashes:** `SEEDS_AND_CONFIG.md`.
- **Integrity.**
  - `SHA256SUMS.txt` covers every file in the package; the notebook checks it first.
  - Outside the package, `../integrity/` (authors' Drive) holds the pre-/post-build hash snapshots. These show that no existing project file was changed while building this package.

## 6. Test record

**Setup of all test runs (15 Oct 2026):**
- **Runtime.** A Google Colab CPU runtime newly assigned for this session; at start `/content` contained only `sample_data`. Python 3.13.16, the package versions in `requirements.txt`, no GPU.
- **Execution.** The package was copied out of Google Drive into a new local folder. `CARE_PD_Reproduce.ipynb` was executed top to bottom with `jupyter nbconvert --execute` in a new kernel, started with an emptied environment (`env -i`), and wrote to a new `WORK` folder.
- **Caveat.** The tests ran on the same virtual machine that built the package; they were not repeated on a second machine.

| Test | Mode | Result |
|---|---|---|
| A | `quick` | **Passed.** 167/167 package files SHA-256 OK. 458 manuscript numbers checked: 455 match; 3 differ from the correctly rounded result value by one unit in the last digit (manuscript rounding slips, listed in `test_reports/MANUSCRIPT_ROUNDING_ERRATA.md`). 9/9 regenerated tables identical to the manuscript tables. 4/4 regenerated figures (Fig. 3, 4, 5, S1) pixel-identical. Run time about 1 min. |
| B | `quick_private` | **Passed.** Z1–Z4 re-computed from the archived out-of-fold predictions with the original seeds and bootstrap sizes (Z1 171 s, Z1 post-hoc 4 s, Z2 445 s, Z3 18 s, Z4 28 s; MoCha #1 code cloned at commit a3c7ad5d). Details below. |
| C | `quick` on the **final ZIP** (extracted into a new folder) | see `Reproducibility_v2/integrity/final_zip_test/` (outside the ZIP, because the ZIP is built before this test) |
| — | `full` | **Not executed** during packaging; see `REPRODUCIBILITY_LIMITATIONS.md` |

**Test B in detail:**
- **Analysis outputs.** 19 of 20 output files were numerically identical to the stored study results (maximum absolute difference 0). This includes the participant-level tables and `z4_unified_inference.csv`.
  - The exception is `synthetic_homogenization_dose.csv` (the semi-synthetic illustration). Its point estimates are identical, but its bootstrap intervals differ by up to 0.008 (see `REPRODUCIBILITY_LIMITATIONS.md`, C7).
- **Z3 decisions and decision files.** The per-walk decisions of Z3 (operators M1–M7) were identical, as were all `decision.json` files.
- **Tables and figures.** All tables and figures regenerated from the re-computed results (including Table 1 and Figures 1–2) were identical to the manuscript versions, except Table S1 and Figure S1, for the reason above.

Evidence: `test_reports/quick/` (comparison tables and value checks). The `quick_private` run outputs are kept privately because they display results computed from private inputs.

## 7. Citation and licence

Please cite the manuscript (citation to be added after publication) and CARE-PD (Adeli et al., NeurIPS 2025 Datasets & Benchmarks).

Licences:
- Code: MIT (`LICENSE`). Aggregate result tables and figures: CC BY 4.0 (`LICENSE-RESULTS.md`).
- Data: CARE-PD licence.
- Third-party code: its own licence.
