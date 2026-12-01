"""Build table content (JSON) for main text and supplement from the public aggregate results."""
import json, sys
import pandas as pd

R = sys.argv[1]  # repo root
A = f"{R}/results_aggregate"; T = f"{R}/manuscript/tables"
f3 = lambda x: f"{x:.3f}".replace("-", "−")
f2 = lambda x: f"{x:.2f}".replace("-", "−")
sg = lambda x: ("+" if x > 0 else "") + f3(x) if abs(x) >= 0.0005 else f3(abs(x))
ci = lambda lo, hi: f"[{f3(lo)}, {f3(hi)}]"
PROT = {"SUBJ5": "Grouped CV", "LOCO": "LOCO"}
tabs = {}

# ---- Table 1
t1 = pd.read_csv(f"{T}/Table1_cohort_structure.csv").set_index("cohort")
unit = {"3DGait": "Walk", "BMCLab": "Participant × medication state", "PD-GaM": "Recording (4 segments)", "T-SDU-PD": "Walk", "Total": "—"}
cls = {"3DGait": "24 / 42 / 14 / 10", "BMCLab": "341 / 276 / 164 / 0", "PD-GaM": "783 / 635 / 248 / 35", "T-SDU-PD": "96 / 118 / 167 / 0", "Total": "1244 / 1071 / 593 / 45"}
rows = []
for c in ["3DGait", "BMCLab", "PD-GaM", "T-SDU-PD", "Total"]:
    r = t1.loc[c]
    rows.append([c, str(int(r.participants)), f"{int(r.walks)}", f"{int(r.walks_per_participant_median)} ({int(r.walks_min)}–{int(r.walks_max)})",
                 unit[c], f"{int(r.homogeneous)} / {int(r.mixed)} / {int(r.single_walk)}", f"{r.mixed_modal_share_mean:.3f}", cls[c]])
tabs["T1"] = dict(caption="Labelled CARE-PD cohorts, annotation units and within-participant label structure (analysis sample, 2951 walks).",
                  header=["Cohort", "Partici-pants", "Walks", "Walks per participant, median (range)", "Annotation unit", "Constant / varying / single-walk", "Mean modal share (varying)", "Walks with label 0 / 1 / 2 / 3ᵃ"],
                  rows=rows, widths=[11, 8, 7, 13, 18, 14, 11, 18], bold_last=True,
                  note="ᵃ Class counts refer to the 2953 released walks, before exclusion of two trimmed BMCLab sequences. Modal share: proportion of a participant's walks carrying their most frequent label.")

# ---- Table 2
t2 = pd.read_csv(f"{T}/Table2_walk_level_baselines.csv")
names = [("majority", "Majority class", "Reference"), ("cohort_prior", "Cohort prior", "Reference"),
         ("speed_LR", "Speed–cadence logistic regression", "Inductive"), ("bio_LR", "Biomechanical logistic regressionᵃ", "Inductive"),
         ("bio_HGB", "Biomechanical gradient boosting", "Inductive"), ("magf_focal", "MotionAGFormer-S + focal-loss head", "Inductive"),
         ("magf_focal_tc", "MotionAGFormer-S head + test-fold centring", "Transductive")]
def cell(p, m, col):
    d = t2[(t2.protocol == p) & (t2.model == m)]
    if d.empty: return "—"
    r = d.iloc[0]
    if col == "mF1":
        return f3(r.mF1_present) + (f" ± {r.mF1_present_sd:.3f}" if pd.notna(r.mF1_present_sd) and r.mF1_present_sd > 0 and r.n_seeds > 1 else "")
    return f3(r.QWK)
rows = [[lab, typ, cell("SUBJ5", m, "mF1"), cell("SUBJ5", m, "qwk"), cell("LOCO", m, "mF1"), cell("LOCO", m, "qwk")] for m, lab, typ in names]
tabs["T2"] = dict(caption="Walk-level performance of the fixed classifiers (mean ± SD over seeds).",
                  header=["Model", "Type", "Grouped CV macro-F1", "Grouped CV QWK", "LOCO macro-F1", "LOCO QWK"], rows=rows,
                  widths=[34, 13, 15, 12, 14, 12],
                  note="Macro-F1 over the classes present in the test labels. QWK, quadratic weighted kappa. LOCO is deterministic for the logistic-regression and gradient-boosting models, so no SD is shown; the cohort prior is undefined under LOCO. ᵃ Three seeds; all other models five.")

# ---- Table 3 decomposition
d = pd.read_csv(f"{A}/Z2_ceiling_analysis/observed_decomposition.csv")
z4 = pd.read_csv(f"{A}/Z4_synthesis/z4_unified_inference.csv")
rows = []
for p in ["SUBJ5", "LOCO"]:
    for s, lab in [("primary: all mixed", "All label-varying"), ("sens: excl 3DGait", "Excluding 3DGait")]:
        r = d[(d.protocol == p) & (d["sample"] == s)].iloc[0]
        key = "Z2 alignment A (mixed participants, all cohorts)" if s.startswith("primary") else "Z2 alignment A, excl 3DGait"
        zz = z4[(z4.protocol == p) & (z4.estimand == key)].iloc[0]
        rows.append([PROT[p], lab, str(int(r.n_participants)), f3(r.a_w), f3(r.a_w0), f3(r.M), f3(r.a_s),
                     f"{f3(r.L)} {ci(r.L_lo, r.L_hi)}", f"{sg(zz.estimate)} {ci(zz.ci_lo, zz.ci_hi)}", f"{sg(r.L0)} {ci(r.L0_lo, r.L0_hi)}", f"{f2(r.CS)} [{f2(r.CS_lo)}, {f2(r.CS_hi)}]"])
# U/L CI to 2dp
for r in rows:
    pass
tabs["T3"] = dict(caption="Exact decomposition of the pooling loss in label-varying participants (participant-equal means; 95% cluster-bootstrap CIs).",
                  header=["Protocol", "Sample", "n", "Walk-level accuracy", "Permutation null", "Modal ceiling M", "Pooled accuracy", "Loss L", "Alignment A", "Structural L₀", "Oracle-unavoidable share U/L"],
                  rows=rows, widths=[8, 11, 4, 7, 7, 7, 7, 12, 12, 12, 13], small=True,
                  note="L = A + L₀ holds exactly at participant level. Alignment intervals are from the unified bootstrap (section 2.7); other intervals use the same resampling scheme. The U/L ratio interval is unstable when L is small.")

# ---- Table 4 operators
sm = pd.read_csv(f"{T}/Table5_Z3_postprocessing_metrics.csv")
ops = [("M1_walk_ind", "Walk-level", "Inductive"), ("M2_subj_ind", "Participant-pooled", "Inductive"),
       ("M3_walk_tc", "Walk-level + test centring", "Transductive"),
       ("M4_walk_tc_qdiv", "Walk-level + centring + operating point (matched comparator)", "Transductive"),
       ("M5_subj_tc", "Pooled + centring", "Transductive"), ("M6_subj_tc_qdiv", "Pooled + centring + operating point", "Transductive"),
       ("M7_shen_full", "Published chain (pooled + centring + operating point + neighbour pooling)", "Transductive")]
rows = []
for m, lab, typ in ops:
    a = sm[(sm.protocol == "SUBJ5") & (sm.method == m)].iloc[0]; b = sm[(sm.protocol == "LOCO") & (sm.method == m)].iloc[0]
    rows.append([lab, typ, f"{f3(a.mF1_present)} ± {a.mF1_present_sd:.3f}", f3(a.acc), f"{f3(b.mF1_present)} ± {b.mF1_present_sd:.3f}", f3(b.acc)])
c1 = z4[(z4.protocol == "SUBJ5") & (z4.estimand == "Z3 C3 mF1_present M7 - M4")].iloc[0]
c2 = z4[(z4.protocol == "LOCO") & (z4.estimand == "Z3 C3 mF1_present M7 - M4")].iloc[0]
rows.append(["Published chain − matched comparator", "", f"{f3(c1.estimate)} {ci(c1.ci_lo, c1.ci_hi)}; Holm p = {c1.p_holm:.3f}", "",
             f"{f3(c2.estimate)} {ci(c2.ci_lo, c2.ci_hi)}; Holm p = {c2.p_holm:.3f}", ""])
tabs["T4"] = dict(caption="Post-processing operators applied to identical MotionAGFormer-head probabilities (mean ± SD over five seeds).",
                  header=["Operator", "Type", "Grouped CV macro-F1", "Grouped CV accuracy", "LOCO macro-F1", "LOCO accuracy"], rows=rows,
                  widths=[36, 12, 16, 10, 16, 10], bold_last=True,
                  note="The head is approximate (retrained within each outer fold, no feature augmentation, participant-grouped epoch selection); only the post-processing functions are identical to the official code. Absolute values are not comparable with the challenge leaderboard.")

# ---- Table 5 primary family
lab = {"Z1 beta_mixed adj (cohort FE + log n), eligible cohorts": "Analysis 1: adjusted difference in pooling effect, label-varying vs constant-label",
       "Z2 alignment A (mixed participants, all cohorts)": "Analysis 2: within-participant alignment A (label-varying)",
       "Z3 C3 mF1_present M7 - M4": "Analysis 3: macro-F1, published chain − matched comparator",
       "Z3 acc M7 - M4, mixed participants": "Analysis 3: accuracy, published chain − matched comparator (label-varying)"}
rows = []
for e, l in lab.items():
    for p in ["SUBJ5", "LOCO"]:
        r = z4[(z4.protocol == p) & (z4.estimand == e)].iloc[0]
        rows.append([l, PROT[p], sg(r.estimate), ci(r.ci_lo, r.ci_hi), f"{r.p_boot_two_sided:.4f}".rstrip("0").rstrip(".") if r.p_boot_two_sided < 0.001 else f"{r.p_boot_two_sided:.3f}", f"{r.p_holm:.3f}"])
tabs["T5"] = dict(caption="Primary family: cohort-stratified participant-cluster bootstrap (B = 2000) with Holm correction over eight tests.",
                  header=["Estimand", "Protocol", "Estimate", "95% CI", "p", "Holm p"], rows=rows, widths=[46, 12, 10, 16, 8, 8],
                  note="The smallest attainable unadjusted p is 0.0005 (1/B), and the smallest Holm-adjusted value is 0.004. The test family was defined after analyses 1–3 were complete (section 2.8).")

# ---- Table 6 recommendations
tabs["T6"] = dict(caption="Reporting recommendations for gait-severity benchmarks with repeated recordings.",
                  header=["Item", "Recommendation", "Rationale from this study"],
                  rows=[["Annotation unit", "State the unit at which each label was assigned (walk, recording, session, medication state, participant) and release an identifier for it.", "Annotation units differed across the four cohorts and were not explicit in all source documentation."],
                        ["Label structure", "Report the number of participants whose labels vary within the participant, and their modal share, for every split.", "The modal share bounds any participant-level decision; it was 0.58 on average in label-varying participants."],
                        ["Decision unit", "Report walk-level metrics and metrics with one decision per annotation unit; justify any coarser pooling.", "Participant pooling lowered accuracy by 0.134 in label-varying participants under grouped CV."],
                        ["Inductive vs transductive", "Report post-processing that uses unlabelled test statistics (centring, neighbour pooling, pooling) separately, against a matched comparator.", "The published chain differed from its matched comparator by −0.112 macro-F1 under grouped CV."],
                        ["Resampling unit", "Estimate uncertainty with a participant-cluster bootstrap; average seeds and models within participant.", "Walks and seeds are not independent observations."],
                        ["Local vs hidden test", "Treat disagreement between local validation and hidden-test results as informative about label structure, not only as noise.", "Pooling was favoured on the hidden test but disfavoured locally."]],
                  widths=[16, 46, 38])

# ---- Supplementary
sup = {}
pr = pd.read_csv(f"{A}/Z1_confounder_analysis/primary_results.csv")
se = pd.read_csv(f"{A}/Z1_confounder_analysis/sensitivity.csv")
smap = {"G1 walk-weighted OLS": "Walk-weighted estimation", "G2 continuous minority fraction (coef per unit mf)": "Continuous minority-label fraction (per unit)",
        "G3 outcome dMAE (positive = aggregation worse)": "Outcome: change in mean absolute error (positive = pooling worse)",
        "G4 model speed_LR": "Speed–cadence logistic regression only", "G4 model bio_LR": "Biomechanical logistic regression only",
        "G4 model bio_HGB": "Biomechanical gradient boosting only", "G4 model magf_focal": "MotionAGFormer head only",
        "G5 incl. magf_focal_tc": "Including the transductive head", "G6 all cohorts incl. PD-GaM (cohort FE)": "All cohorts including PD-GaM",
        "S mean dacc in homogeneous (eligible cohorts)": "Mean pooling effect, constant-label", "S mean dacc in mixed (eligible cohorts)": "Mean pooling effect, label-varying"}
rows = []
for p in ["SUBJ5", "LOCO"]:
    r = pr[pr.protocol == p].iloc[0]
    rows += [[PROT[p], "Adjusted coefficient (analysis-1 bootstrap, B = 1000–2000)", f3(r.beta_adj), ci(r.beta_lo, r.beta_hi)],
             [PROT[p], "HC3 robust interval", f3(r.beta_adj), ci(r.beta_hc3_lo, r.beta_hc3_hi)],
             [PROT[p], "Unadjusted difference", f3(r.unadj_diff), ci(r.unadj_lo, r.unadj_hi)],
             [PROT[p], "Walk-count matching (caliper 0.5 on log walk count)", f3(r.match_att), ci(r.match_lo, r.match_hi)],
             [PROT[p], "Cohort × log₂ walk-count stratification", f3(r.strat_est), ci(r.strat_lo, r.strat_hi)],
             [PROT[p], "Within-cohort permutation test (one-sided p)", f"p = {r.perm_p_one_sided:.4f}", "—"],
             [PROT[p], "Standardised coefficient (pooled within-cohort SD)", f2(r.beta_std), "—"]]
    for _, s in se[se.protocol == p].iterrows():
        rows.append([PROT[p], smap.get(s.analysis, s.analysis), sg(s.estimate), ci(s.lo, s.hi)])
sup["S2"] = dict(caption="Analysis 1: supporting and sensitivity analyses of the label-variation coefficient (eligible cohorts, n = 77 unless stated).",
                 header=["Protocol", "Analysis", "Estimate", "95% CI"], rows=rows, widths=[13, 55, 14, 18],
                 note="Intervals for the primary coefficient in the main text come from the unified bootstrap (table 5) and differ from those here by bootstrap noise only. HC3: heteroskedasticity-consistent standard errors.")
wc = pd.read_csv(f"{A}/Z1_confounder_analysis/within_cohort.csv")
rows = []
for _, r in wc.iterrows():
    if not r.eligible:
        rows.append([PROT[r.protocol], r.cohort, f"{int(r.n_mixed)} / {int(r.n_homog)}", "not eligible (one constant-label participant)", "—", "—", "—"]); continue
    rows.append([PROT[r.protocol], r.cohort, f"{int(r.n_mixed)} / {int(r.n_homog)}", f"{f3(r['diff'])} {ci(r.diff_lo, r.diff_hi)}", f2(r.hedges_g),
                 f"{f3(r.beta_logn_adj)} {ci(r.beta_logn_lo, r.beta_logn_hi)}", f"{r.walks_median_mixed:g} / {r.walks_median_homog:g}"])
sup["S3"] = dict(caption="Analysis 1: within-cohort differences in pooling effect (label-varying minus constant-label).",
                 header=["Protocol", "Cohort", "n varying / constant", "Difference [95% CI]", "Hedges' g", "Adjusted for log walk count [95% CI]", "Median walks varying / constant"],
                 rows=rows, widths=[11, 11, 11, 22, 9, 22, 14], small=True)
s2 = pd.read_csv(f"{T}/TableS2_decomposition_by_cohort_model.csv")
mname = {"speed_LR": "Speed–cadence LR", "bio_LR": "Biomechanical LR", "bio_HGB": "Biomechanical GB", "magf_focal": "MotionAGFormer head"}
rows = []
for _, r in s2.iterrows():
    grp = r.cohort if isinstance(r.cohort, str) else mname[r.model]
    rows.append([PROT[r.protocol], ("Cohort: " if isinstance(r.cohort, str) else "Model: ") + grp, str(int(r.n_participants)), f3(r.L), f"{sg(r.A)} {ci(r.A_lo, r.A_hi)}", sg(r.L0)])
sup["S3b"] = dict(caption="Analysis 2: decomposition of the pooling loss by cohort and by classifier (label-varying participants).",
                  header=["Protocol", "Stratum", "n", "Loss L", "Alignment A [95% CI]", "Structural L₀"], rows=rows, widths=[13, 32, 6, 11, 25, 13])
s3 = pd.read_csv(f"{T}/TableS3_Z3_contrasts_B1000.csv")
cmap = {"C1_M2-M1": "Pooled − walk-level (inductive)", "C2_M7-M3": "Published chain − walk-level with centring", "C3_M7-M4": "Published chain − matched comparator",
        "C4_M5-M3": "Pooled − walk-level (both with centring)", "C5_M7-M6": "Effect of neighbour pooling", "C6_M6-M5": "Effect of operating point (pooled)"}
rows = [[PROT[r.protocol], cmap[r.contrast], "Macro-F1" if r.metric == "mF1_present" else "Accuracy", f"{sg(r['diff'])} {ci(r.lo, r.hi)}"] for _, r in s3.iterrows()]
sup["S4"] = dict(caption="Analysis 3: component contrasts of the published post-processing chain (participant-cluster bootstrap, B = 1000; not multiplicity-adjusted).",
                 header=["Protocol", "Contrast", "Metric", "Difference [95% CI]"], rows=rows, widths=[13, 47, 13, 27])
lab2 = {"Z1 beta_mixed adj, excl 3DGait (post-hoc in Z1)": "Analysis 1 coefficient, excluding 3DGait (post hoc)",
        "Z1 mean dacc homogeneous participants (subject - walk accuracy)": "Pooling effect in constant-label participants",
        "Z2 alignment A, excl 3DGait": "Alignment A, excluding 3DGait",
        "Z3 C3 mF1_present M7 - M4, excl 3DGait walks": "Macro-F1 contrast, excluding 3DGait",
        "Z3 acc M7 - M4, mixed, excl 3DGait": "Accuracy contrast in label-varying participants, excluding 3DGait",
        "Z3 acc M7 - M4, homogeneous participants": "Accuracy contrast in constant-label participants"}
rows = []
for e, l in lab2.items():
    for p in ["SUBJ5", "LOCO"]:
        r = z4[(z4.protocol == p) & (z4.estimand == e)].iloc[0]
        rows.append([l, PROT[p], sg(r.estimate), ci(r.ci_lo, r.ci_hi), f"{r.p_boot_two_sided:.4f}" if r.p_boot_two_sided < 0.001 else f"{r.p_boot_two_sided:.3f}", f"{r.p_bh:.3f}"])
sup["S5"] = dict(caption="Secondary family: sensitivity and complementary estimates (cluster bootstrap, B = 2000; Benjamini–Hochberg over 12 tests).",
                 header=["Estimand", "Protocol", "Estimate", "95% CI", "p", "BH q"], rows=rows, widths=[46, 12, 10, 16, 8, 8])
h4 = pd.read_csv(f"{T}/Table6_H4_negative_result.csv")
h4 = h4[h4.metric == "mF1"]
hn = {"speed_LR": "Speed–cadence LR", "bio_HGB": "Biomechanical GB", "magf_LR": "MotionAGFormer LR"}
rows = [[PROT[r.protocol], hn[r.model], "Observed multi-recording" if r.structure == "multi" else "Simulated single unit", f3(r.A0), f3(r.A1), f3(r.A2)]
        for _, r in h4.sort_values(["protocol", "model", "structure"], ascending=[False, True, True]).iterrows()]
sup["S6"] = dict(caption="Negative result: heterogeneity-adaptive pooling (macro-F1 over classes present).",
                 header=["Protocol", "Base model", "Structure", "Walk-level", "Participant-pooled", "Adaptive"], rows=rows, widths=[13, 22, 25, 13, 14, 13],
                 note="The adaptive rule was selected per outer fold on inner out-of-fold predictions and training labels only. The pre-specified success rule (significantly better than both baselines) was met in 0 of 12 settings. Inner out-of-fold predictions were regenerated within each outer training fold, so walk-level values can differ slightly from table 2.")
s1 = pd.read_csv(f"{T}/TableS1_SYNTHETIC_homogenization_dose.csv")
s1 = s1[s1["sample"] == "primary: all mixed"]
rows = [[PROT[r.protocol], f"{r.dose_t:.2f}", "observed" if r.data_type.startswith("observed") else "synthetic", f3(r.mf), f"{sg(r.L)} {ci(r.L_lo, r.L_hi)}", f"{sg(r.A)} {ci(r.A_lo, r.A_hi)}", f"{sg(r.L0)} {ci(r.L0_lo, r.L0_hi)}"] for _, r in s1.iterrows()]
sup["S1"] = dict(caption="Semi-synthetic label-homogenisation illustration (label-varying participants; 20 repetitions per dose). Synthetic rows are not observed results.",
                 header=["Protocol", "Dose t", "Data", "Minority-label fraction", "Loss L", "Alignment A", "Structural L₀"], rows=rows, widths=[12, 8, 10, 12, 20, 19, 19], small=True,
                 note="A random fraction of each participant's non-modal walks is relabelled to the participant's modal label, with predictions held fixed; t = 1 is the observed data. The structural term stayed between about −0.03 and +0.01 at every dose.")
json.dump(dict(main=tabs, sup=sup), open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print("ok", list(tabs), list(sup))
