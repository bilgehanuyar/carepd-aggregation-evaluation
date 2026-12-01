# Z2 Analysis Plan — Modal-label ceiling vs beyond-ceiling loss (FROZEN)

Status: frozen BEFORE any Z2 quantity was computed. Its sha256 is recorded in results/Z2_ceiling_analysis/PLAN_FREEZE.txt, and the analysis script refuses to run if the plan changes.
Date: 2026-10-14.
Known beforehand (from Z1): participant-level deltas, which are subject − walk accuracy averaged over models and seeds. None of the Z2 decomposition terms below have been computed.

## 1. Data (read-only)
- results/validated_v2/oof/{PROTO}_{MODEL}_s{SEED}.npz (key P) and oof/index_v2.csv (labels, uid, cohort).
- Primary models: speed_LR, bio_LR, bio_HGB, magf_focal. Seeds are the same as in Z1.
- No training, no new features, no H4 work, and no hidden test data.
- Outputs are written only to results/Z2_ceiling_analysis/.

## 2. Notation (for participant i with n_i ≥ 2 walks, for one model × seed)
- y_ij: walk labels. ŵ_ij: walk-level prediction (argmax P). ŝ_i: subject-level prediction, the argmax of the participant's mean P, assigned to all of the participant's walks.
- a_w = mean_j 1[ŵ_ij = y_ij]: walk-level accuracy.
- a_s = mean_j 1[ŝ_i = y_ij]: subject-level accuracy.
- **Analytic ceiling** M_i = max_c n_ic / n_i, the modal-label share. For any subject-level (constant-within-participant) prediction, a_s ≤ M_i.
- **Within-participant permutation null.** The walk predictions are randomly re-assigned to the participant's own walks. This keeps the participant's prediction multiset, label multiset, cohort and fold.
  - Its expectation is analytic: a_w^0 = Σ_c (#{j: ŵ_ij = c}/n_i)(n_ic/n_i).
  - a_s is unchanged under this null, because the mean of P is permutation-invariant.
- Loss: L = a_w − a_s (positive means aggregation hurts; L = −Δacc of Z1).

## 3. Exact decomposition (per participant; averaged over seeds within a model, then over the 4 models)
L = A + L0, where:
- A = a_w − a_w^0. This is the **alignment / beyond-null** component: walk-level predictions match which walks carry which label more than chance. It is the only part reflecting genuine walk-level tracking of within-participant label variation.
- L0 = a_w^0 − a_s. This is the **structural/mechanical** component, fully determined by the participant's label distribution (ceiling) and prediction distribution, with no walk-specific information.

L0 is further split as L0 = (a_w^0 − M) + (M − a_s), giving:
- (a_w^0 − M): chance-level walk agreement relative to the ceiling.
- S = M − a_s ≥ 0: the aggregated label is not the modal label.

Also reported: the unavoidable-oracle loss U = max(0, a_w − M), i.e. the loss that even a perfect subject-level aggregator choosing the modal label would incur.

For homogeneous participants (M = 1), a_w^0 = a_w exactly, so A ≡ 0 by construction. These participants are reported descriptively only.

## 4. Primary quantities (label-mixed participants, n ≥ 2)
Participant-equal means are used, with 95% CIs from a participant bootstrap stratified by cohort (B = 2000, seed 20261014):
- mean L, mean A, mean L0, mean U, mean S.
- Mechanical share MS = mean L0 / mean L (ratio of means; bootstrap CI). It is undefined if mean L ≤ 0.
- Ceiling-oracle share CS = mean U / mean L.
- Every quantity is computed separately for SUBJ5 and LOCO.

Sample definitions:
- (i) PRIMARY: all mixed participants in all four cohorts. No comparison group is needed, so the positivity rule of Z1 does not apply.
- (ii) Sensitivity: 3DGait excluded.
- (iii) Sensitivity: Z1-eligible cohorts only (3DGait, BMCLab, T-SDU-PD).
- (iv) Per cohort: descriptive values with CIs.
- (v) Per model: seed-averaged.

Pre-specified additional check: a one-sided permutation-style test of A > 0. This is the bootstrap CI for mean A, plus a cohort-stratified sign-flip test on the participant-level A_i (5000 flips).

## 5. Semi-synthetic analysis (SYNTHETIC — kept separate from observed results)
- **Purpose:** show how the loss and its components scale with within-participant label heterogeneity when predictions are held fixed. This is purely illustrative; no clinical meaning is claimed.
- **Construction:**
  - For each mixed participant and dose t ∈ {0, 0.25, 0.5, 0.75, 1}, a random fraction (1 − t) of the participant's non-modal walks is relabeled to that participant's own modal label. 20 replicates per t, fixed seeds.
  - No new label values are introduced and no walks are moved between participants.
  - Predictions are not changed.
  - t = 1 reproduces the observed labels. t = 0 makes every participant label-homogeneous.
- **Reported per t:** mean minority fraction, M, L, A, L0, U (participant-equal; replicate-averaged within participant; cohort-stratified bootstrap CI).
- The output files are named synthetic_*.csv and are never pooled with observed results.
- Caveat stated in advance: the models were trained on real labels, so changing evaluation labels does not reproduce how models would behave on truly homogeneous patients.

## 6. Pre-specified decision rule (scientific originality for the Q1 main project)
"Beyond-ceiling finding" = BEYOND if all of the following hold:
- (a) In BOTH SUBJ5 and LOCO (primary sample), mean A > 0 with 95% CI excluding 0, and mean A ≥ 0.03.
- (b) In BOTH protocols, the mechanical share MS < 0.5, i.e. most of the loss is beyond the structural null.
- (c) In SUBJ5 with 3DGait excluded, mean A > 0 with CI excluding 0.

"LARGELY MATHEMATICAL" if MS ≥ 0.5 in both protocols, or if A's CI includes 0 in both protocols.

"MIXED" otherwise.

**Consequences, fixed now:**
- LARGELY MATHEMATICAL → NO-GO for the Q1 main project (the result may be reported as a short methodological note or thesis section).
- MIXED → NO-GO for the Q1 main project; possible Q2 or short-paper material with narrowed claims.
- BEYOND → scientific originality is plausible. Proceeding to Z3/Z4 still requires the user's explicit approval.

## 7. Not done
- No Z3/Z4, no new methods, no re-tuning, and no plan changes after results.
- Seeds and models are never treated as independent participants.
- Synthetic results are never presented as clinical evidence.
