# Z1 Analysis Plan — Confounder-controlled label-heterogeneity analysis (FROZEN)

Status: frozen BEFORE any Z1 outcome (walk vs subject per-participant performance) was computed.
Date: 2026-10-14. The sha256 of this file is recorded in results/Z1_confounder_analysis/PLAN_FREEZE.txt before the analysis script is run.
Information seen before freezing (non-outcome only): OOF file list and index columns; per-cohort counts of label-homogeneous / label-mixed participants and their walk counts (labels only, no predictions):
- 3DGait: 27 homogeneous (n≈2.1 walks), 16 mixed (n=2)
- BMCLab: 15 homogeneous (mean 31.8 walks), 8 mixed (mean 37.8)
- PD-GaM: 1 homogeneous, 29 mixed (~56 walks)
- T-SDU-PD: 5 homogeneous (incl. 1 single-walk participant), 9 mixed
Previously known (validated_v2, pooled walk-level accuracy decomposition): homogeneous +0.043 / mixed −0.137 (SUBJ5). Z1 tests whether this survives control for cohort and walk count.

## 1. Data (read-only)
- results/validated_v2/oof/{PROTO}_{MODEL}_s{SEED}.npz (key P, aligned to oof/index_v2.csv rows; 2951 walks, 110 participants).
- No retraining, no new features, no changes to existing files. Outputs only under results/Z1_confounder_analysis/.

## 2. Predictions compared
- Walk-level prediction: argmax P_w.
- Subject-level prediction: argmax of the mean of P over all walks of the same participant (uid), assigned to every walk of that participant (identical to the validated_v2 "subject" aggregation; within each protocol a participant's walks are all in the same test fold).
- Models (primary set, inductive only): speed_LR, bio_LR, bio_HGB, magf_focal.
  - SUBJ5 seeds: speed_LR 0–4, bio_LR 0–2, bio_HGB 0–4, magf_focal 0–4. LOCO: speed_LR s0, bio_LR s0, bio_HGB s0, magf_focal s0–4.
- Excluded from primary: magf_focal_tc (transductive; sensitivity only), majority and cohort_prior (constant within participant, so Δ ≡ 0 by construction).

## 3. Participant-level outcome
For participant i, model m, seed s:
- acc_walk = fraction of the participant's walks with walk-level prediction = label.
- acc_subj = the same fraction with the subject-level prediction.
- Δacc = acc_subj − acc_walk (positive means aggregation helps).

Aggregation over repeats:
1. Average Δ over seeds within each model, so seeds are never independent samples.
2. Average over the 4 primary models to give one Δ_i per participant per protocol (primary outcome).

Secondary outcome: ΔMAE = MAE_subj − MAE_walk on the argmax ordinal score (negative means aggregation helps), averaged the same way.

## 4. Exposure and covariates
- Primary exposure: mixed_i = 1 if the participant's walk labels take ≥2 distinct values, else 0.
- Secondary exposure (continuous): minority fraction mf_i = 1 − (share of the participant's modal label).
- Covariates: cohort (fixed effect); log(n_walks_i).
- Note recorded a priori: for a mixed participant, subject-level accuracy is bounded above by the modal share (1 − mf_i). The association is therefore partly mechanical. Z1 asks whether it remains after cohort and walk count are controlled; it does not establish a causal effect of heterogeneity on model error.

## 5. Analysis sample and positivity
- Participants with n_walks = 1 are excluded, because Δ ≡ 0 by construction (3 participants: 3DGait 2, T-SDU-PD 1).
- A cohort is eligible for comparative estimates only if it has ≥4 homogeneous and ≥4 mixed participants with n_walks ≥ 2.
- Expected eligible cohorts: 3DGait, BMCLab and T-SDU-PD. PD-GaM is not eligible (1 homogeneous participant) and is reported descriptively only, with no heterogeneity-effect estimate.
- Primary sample = participants in eligible cohorts.

## 6. Analyses (each run separately for SUBJ5 and LOCO)
A. **Descriptives:** per cohort × mixed, report n participants, n walks, mean acc_walk, acc_subj and Δacc.

B. **Unadjusted difference:** mean Δ(mixed) − mean Δ(homogeneous), participant-equal weights, in eligible cohorts.

C. **PRIMARY — adjusted model:**
   - OLS: Δacc_i ~ mixed_i + C(cohort) + log(n_walks_i), participant-equal weights, eligible cohorts.
   - Estimate = coefficient of mixed.
   - 95% CI from participant bootstrap stratified by cohort (B = 2000, seed 20261014; percentile). HC3 robust CI also reported.
   - Effect sizes: coefficient in accuracy units, and the coefficient divided by the pooled within-cohort SD of Δ (standardized).

D. **Within-cohort comparisons (eligible cohorts):**
   - Difference in mean Δ (mixed − homogeneous) with stratified bootstrap CI.
   - Hedges' g.
   - Within-cohort OLS with log(n_walks).

E. **Matching on walk count:**
   - Within each eligible cohort, match each mixed participant to the nearest homogeneous participant on log(n_walks), with replacement, caliper 0.5.
   - ATT = mean(Δ_mixed − Δ_matched); report the number unmatched.
   - CI by bootstrap: resample participants within cohort, then rematch.

F. **Stratification on walk count:**
   - Within cohort, define strata by floor(log2 n_walks).
   - Compute the mixed − homogeneous difference in each stratum that has both types; pool with weights proportional to the number of mixed participants.
   - Bootstrap CI.

G. **Sensitivity analyses:**
   1. Walk-weighted OLS (weights = n_walks).
   2. Continuous exposure mf_i instead of mixed_i, in all eligible-cohort participants.
   3. Secondary outcome ΔMAE.
   4. Each primary model separately (seed-averaged).
   5. magf_focal_tc added to the model average.
   6. All four cohorts included with cohort FE; reported only as sensitivity, since PD-GaM contributes almost no contrast.
   7. Permutation test of mixed within cohort for the adjusted coefficient (2000 permutations).

## 7. Pre-specified decision rule
Let β_P = PRIMARY adjusted coefficient (C) in a protocol.

**ROBUST** if all of the following hold:
- (i) In both SUBJ5 and LOCO, β_P < 0 with the 95% bootstrap CI excluding 0.
- (ii) In both protocols, β_P ≤ −0.05 (smallest effect of interest: 5 percentage points of accuracy).
- (iii) The matching (E) or stratified (F) estimate has the same sign, with its CI excluding 0, in at least one protocol, and is not significantly of opposite sign in the other.
- (iv) No eligible cohort has a within-cohort CI entirely above 0.

**VANISHED** if β_P's CI includes 0 in both protocols, or if β_P > −0.05 in both protocols.

**PARTIAL** otherwise.

**Consequences (fixed now):**
- VANISHED → NO-GO for the CARE-PD methodology paper.
- PARTIAL → NO-GO for the methodology paper as a headline claim. The finding may be reported in the thesis as limited evidence.
- ROBUST → recommend proceeding to Z2–Z4, subject to the user's explicit approval (Z2–Z4 will not be started automatically).

## 8. Things that will not be done
- No re-running of models, no new seeds, and no changes to this plan after outcomes are seen.
- Any deviation is logged as a deviation with a reason.
- Seed- or model-level rows are not treated as independent participants.
