# Subject-level aggregation and within-participant label variation in CARE-PD

Code, frozen analysis plans and aggregate results for a methodological evaluation of **subject-level posterior aggregation** in multi-site Parkinsonian gait-severity assessment (MDS-UPDRS item 3.10) on the public [CARE-PD](https://huggingface.co/datasets/vida-adl/CARE-PD) benchmark.

**Question.** When gait-severity labels are assigned per walk, recording or medication state, a participant can carry several different labels. Averaging walk-level predictions into one participant-level decision then imposes a ceiling on achievable accuracy. This repository evaluates when that aggregation helps and when it removes information, under participant-grouped five-fold cross-validation and leave-one-cohort-out validation.

> This repository contains **no clinical data, no labels and no per-walk or per-participant predictions**. Every file was audited before release (`PUBLIC_ARCHIVE_AUDIT.csv`).

## Quick start (about 2 minutes, CPU only)

```bash
git clone https://github.com/bilgehanuyar/carepd-aggregation-evaluation.git
cd carepd-aggregation-evaluation
pip install -r requirements.txt   # only numpy, pandas, matplotlib are needed for quick mode
jupyter nbconvert --to notebook --execute CARE_PD_Reproduce.ipynb --output executed.ipynb
```

Or open `CARE_PD_Reproduce.ipynb` in Google Colab, keep `MODE = 'quick'`, and choose *Runtime → Run all*.

The `quick` mode:
1. verifies the SHA-256 checksum of every file (`SHA256SUMS.txt`);
2. regenerates the result tables and Figures 3, 4, 5 and S1 from the aggregate results;
3. compares them with the archived versions and checks the numbers reported in the manuscript.

The run stops with an error if anything differs.

## Reproduction levels

| Mode | Needs | Reproduces |
|---|---|---|
| `quick` | this repository only | all tables and figures computed from aggregate results (exact) |
| `quick_private` | + private out-of-fold predictions and labels (on request, see below) | the full statistical analysis with the original seeds and bootstrap sizes (exact) |
| `full` | + CARE-PD download, third-party code and checkpoint, a GPU | the whole pipeline from raw data (close, not bit-exact) |

Details: [`README_REPRODUCE.md`](README_REPRODUCE.md) and [`REPRODUCIBILITY_LIMITATIONS.md`](REPRODUCIBILITY_LIMITATIONS.md).

## Analyses

| Analysis | What it estimates | Script | Frozen plan |
|---|---|---|---|
| Heterogeneity × aggregation | Cohort- and walk-count-adjusted difference in aggregation-related accuracy change between participants with mixed and constant labels | `code/portable/analysis/Z1_confounder_analysis/` | `analysis_plans/Z1_confounder_analysis/` |
| Ceiling / alignment decomposition | Split of aggregation loss into walk–label alignment beyond a within-participant permutation null and a structural component | `code/portable/analysis/Z2_ceiling_analysis/` | `analysis_plans/Z2_ceiling_analysis/` |
| Challenge post-processing | Published MoCha 2026 first-place post-processing versus matched walk-level prediction, on identical posteriors | `code/portable/analysis/Z3_replication/` | `analysis_plans/Z3_replication/` |
| Unified inference | Cohort-stratified participant-cluster bootstrap (B = 2000) with Holm correction over the primary contrasts | `code/portable/analysis/Z4_synthesis/` | — |
| Adaptive aggregation (negative result) | Heterogeneity-adaptive aggregation rule selected on inner folds only | `code/portable/src/h4/` | `analysis_plans/h4_pilot/` |

`code/manuscript_pmea/` regenerates the figures and tables of the Physiological Measurement manuscript from aggregate results.

`code/original/` holds byte-identical copies of the study code. `code/portable/` holds the same code with the hard-coded project root replaced by the environment variable `CAREPD_ROOT` (every change is listed in `code/PATCHES.md`).

## Data

CARE-PD is distributed by its authors under CC BY-NC-ND 4.0 and is **not** redistributed here. Download it from Hugging Face (`vida-adl/CARE-PD`) or Borealis Dataverse (doi:10.5683/SP3/TWIKMK) under its terms. You can check the files against `environment/study_runtime_2026-10-14/raw_data_sha256.csv`.

Private derived files (out-of-fold predictions with labels) can be requested from the author. They are shared only with researchers who have accepted the CARE-PD terms (`REPRODUCIBILITY_LIMITATIONS.md`, section E).

## Citation

If you use this code, please cite the accompanying manuscript (reference to be added on publication; see `CITATION.cff`) and the CARE-PD dataset:

> Adeli V, et al. CARE-PD: A multi-site anonymized clinical dataset for Parkinson's disease gait assessment. NeurIPS 2025 Datasets and Benchmarks Track. https://doi.org/10.52202/085713-4391

## Licences

- Code written for this study: MIT ([`LICENSE`](LICENSE)).
- Aggregate result tables and figures: CC BY 4.0 ([`LICENSE-RESULTS.md`](LICENSE-RESULTS.md)).
- CARE-PD data and third-party code keep their own licences ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

## Contact

Bilgehan Uyar, Department of Electrical and Electronics Engineering, Ege University, İzmir, Türkiye. ORCID [0009-0000-6557-7896](https://orcid.org/0009-0000-6557-7896).
