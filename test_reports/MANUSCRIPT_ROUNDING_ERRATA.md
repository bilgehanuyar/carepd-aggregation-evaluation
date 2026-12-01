# Manuscript v1: rounding slips found by the automatic value check

The quick verification compared 458 numbers printed in the manuscript (v1, 15 Oct 2026) with the stored result files. In 3 cases the printed value is off by one unit in the last digit from the correctly rounded result value. The results themselves are unchanged and correct; only the text needs fixing. The manuscript file was not modified.

| Location in manuscript | Printed | Result file value | Correct rounding |
|---|---|---|---|
| Table 3, secondary family, "Z3: accuracy M7 - M4, mixed, excl. 3DGait", SUBJ5, upper CI | -0.081 | -0.080499 (Z4_synthesis/z4_unified_inference.csv) | **-0.080** |
| Table 4, LOCO, "Z1-eligible cohorts", U/L lower CI | 0.37 | 0.364810 (Z2_ceiling_analysis/observed_decomposition.csv, CS_lo) | **0.36** |
| Table S6, LOCO, BMCLab, Hedges' g | -0.35 | -0.344665 (Z1_confounder_analysis/within_cohort.csv) | **-0.34** |

None of these values is used in a decision, test or conclusion.
