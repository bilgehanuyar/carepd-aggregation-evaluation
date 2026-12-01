"""Redraw manuscript figures from the public aggregate results (no participant-level data)."""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = sys.argv[1]            # results_aggregate folder
OUT = sys.argv[2]          # output folder
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LGRAY, INK, INK2 = "#8a8f98", "#d9dce1", "#191919", "#555555"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 600, "figure.dpi": 150,
})
PROT = {"SUBJ5": "Participant-grouped CV", "LOCO": "Leave-one-cohort-out"}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold",
            fontsize=9.5, va="bottom", ha="right", color=INK)


# ---------------- Figure 1: concept + cohort composition ----------------
t1 = pd.read_csv(f"{R}/../manuscript/tables/Table1_cohort_structure.csv")
fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.35)
ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis("off")
panel(ax, "a")
# illustrative participant with six walks; labels change between two recordings
labels = [1, 1, 1, 2, 2, 2]
walkpred = [1, 1, 2, 2, 2, 1]
pooled = [1] * 6
rows = [("Annotated label", labels), ("Walk-level decision", walkpred), ("Participant-pooled decision", pooled)]
ys = [5.6, 3.7, 1.8]
for (name, vals), y in zip(rows, ys):
    ax.text(0.0, y + 0.95, name, fontsize=8.3, color=INK, ha="left", va="center")
    for j, v in enumerate(vals):
        x = 0.25 + j * 1.18
        face = BLUE if v == 1 else ORANGE
        ax.add_patch(FancyBboxPatch((x, y - 0.35), 0.95, 0.7, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=face, ec="white", lw=1.5))
        ax.text(x + 0.475, y, str(v), color="white", ha="center", va="center", fontsize=9, fontweight="bold")
        if name != "Annotated label":
            ok = v == labels[j]
            ax.text(x + 0.475, y - 0.62, "✓" if ok else "✗", ha="center", va="center",
                    fontsize=8.5, color=INK if ok else "#b3261e")
ax.text(7.45, 3.7, "accuracy 4/6", va="center", fontsize=8.2, color=INK)
ax.text(7.45, 1.8, "accuracy 3/6\n(cannot exceed\nmodal share 3/6)", va="center", fontsize=8.2, color=INK)
ax.plot([0.25, 3.68], [6.75, 6.75], color=INK2, lw=0.8)
ax.plot([3.79, 7.22], [6.75, 6.75], color=INK2, lw=0.8)
ax.text(1.95, 6.95, "recording A", ha="center", fontsize=7.6, color=INK2)
ax.text(5.5, 6.95, "recording B", ha="center", fontsize=7.6, color=INK2)

ax2 = fig.add_subplot(gs[1]); panel(ax2, "b")
d = t1[t1.cohort != "Total"].copy()
order = ["PD-GaM", "BMCLab", "3DGait", "T-SDU-PD"]
d = d.set_index("cohort").loc[order]
unit = {"PD-GaM": "recording", "BMCLab": "participant × medication", "3DGait": "walk", "T-SDU-PD": "walk"}
y = np.arange(len(order))[::-1]
ax2.barh(y, d.homogeneous, color=BLUE, height=0.6, label="Constant label", edgecolor="white", lw=1)
ax2.barh(y, d.mixed, left=d.homogeneous, color=ORANGE, height=0.6, label="≥2 label values", edgecolor="white", lw=1)
ax2.barh(y, d.single_walk, left=d.homogeneous + d.mixed, color=LGRAY, height=0.6, label="Single walk", edgecolor="white", lw=1)
for yi, c in zip(y, order):
    r = d.loc[c]
    ax2.text(r.participants + 0.8, yi, f"{int(r.homogeneous)} / {int(r.mixed)}", va="center", fontsize=7.8, color=INK)
ax2.set_yticks(y)
ax2.set_yticklabels([f"{c}\n({unit[c]})" for c in order], fontsize=7.6)
ax2.set_xlabel("Participants")
ax2.set_xlim(0, 52)
ax2.xaxis.grid(True, color="#eeeeee", lw=0.6); ax2.set_axisbelow(True)
ax2.legend(loc="lower right", fontsize=7.3, handlelength=1.2)
ax2.set_title("Annotation unit and label structure", fontsize=8.8, color=INK, loc="left")
save(fig, "Figure1_concept_and_cohorts")

# ---------------- Figure 2: heterogeneity effect ----------------
z4 = pd.read_csv(f"{R}/Z4_synthesis/z4_unified_inference.csv")
wc = pd.read_csv(f"{R}/Z1_confounder_analysis/within_cohort.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
for ax, prot, letter in zip(axes, ["SUBJ5", "LOCO"], "ab"):
    panel(ax, letter)
    rows = []
    adj = z4[(z4.protocol == prot) & z4.estimand.str.startswith("Z1 beta_mixed adj (cohort FE")].iloc[0]
    rows.append(("Adjusted difference\n(3 eligible cohorts, n = 77)", adj.estimate, adj.ci_lo, adj.ci_hi, BLUE, 9))
    ex = z4[(z4.protocol == prot) & z4.estimand.str.contains("excl 3DGait") & z4.estimand.str.startswith("Z1")].iloc[0]
    rows.append(("Excluding 3DGait (post hoc)", ex.estimate, ex.ci_lo, ex.ci_hi, GRAY, 7))
    for c in ["3DGait", "BMCLab", "T-SDU-PD"]:
        r = wc[(wc.protocol == prot) & (wc.cohort == c)].iloc[0]
        rows.append((f"{c} only ({int(r.n_mixed)} vs {int(r.n_homog)})", r["diff"], r.diff_lo, r.diff_hi, AQUA, 7))
    yy = np.arange(len(rows))[::-1]
    for yi, (lab, e, lo, hi, col, ms) in zip(yy, rows):
        ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(e, yi, "o", color=col, ms=ms, mec="white", mew=1.2)
    ax.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows] if letter == "a" else [""] * len(rows), fontsize=7.6)
    ax.set_title(PROT[prot], fontsize=8.8, loc="left", color=INK)
    ax.xaxis.grid(True, color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(-0.26, 0.17)
fig.supxlabel("Difference in accuracy change on pooling (label-varying minus constant-label participants)", fontsize=8.2, y=-0.04)
fig.tight_layout()
save(fig, "Figure2_heterogeneity_effect")

# ---------------- Figure 3: decomposition ----------------
dec = pd.read_csv(f"{R}/Z2_ceiling_analysis/observed_decomposition.csv")
byc = pd.read_csv(f"{R}/Z2_ceiling_analysis/observed_by_cohort.csv")
fig = plt.figure(figsize=(7.2, 2.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.32)
ax = fig.add_subplot(gs[0]); panel(ax, "a")
terms = [("a_w", "Walk-level accuracy", BLUE), ("a_w0", "Permutation null", LGRAY),
         ("M", "Modal-label ceiling", AQUA), ("a_s", "Pooled accuracy", ORANGE)]
w = 0.19
for k, prot in enumerate(["SUBJ5", "LOCO"]):
    r = dec[(dec.protocol == prot) & (dec["sample"] == "primary: all mixed")].iloc[0]
    for i, (key, lab, col) in enumerate(terms):
        x = k + (i - 1.5) * (w + 0.02)
        v, lo, hi = r[key], r[f"{key}_lo"], r[f"{key}_hi"]
        ax.bar(x, v, width=w, color=col, edgecolor="white", lw=1, label=lab if k == 0 else None)
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)
        ax.text(x, hi + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, color=INK)
ax.set_xticks([0, 1]); ax.set_xticklabels([PROT["SUBJ5"], PROT["LOCO"]], fontsize=7.8)
ax.set_ylabel("Participant-equal mean")
ax.set_ylim(0, 0.8)
ax.yaxis.grid(True, color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
ax.legend(ncol=2, fontsize=7.2, loc="lower center", bbox_to_anchor=(0.55, 1.03), handlelength=1.1, columnspacing=1.0)
ax2 = fig.add_subplot(gs[1]); panel(ax2, "b")
cohorts = ["PD-GaM", "3DGait", "BMCLab", "T-SDU-PD"]
yy = np.arange(len(cohorts))[::-1]
for prot, col, off in [("SUBJ5", BLUE, 0.13), ("LOCO", ORANGE, -0.13)]:
    for yi, c in zip(yy, cohorts):
        r = byc[(byc.protocol == prot) & (byc.cohort == c)].iloc[0]
        ax2.plot([r.A_lo, r.A_hi], [yi + off] * 2, color=col, lw=2, solid_capstyle="round")
        ax2.plot(r.A, yi + off, "o", color=col, ms=6, mec="white", mew=1,
                 label=PROT[prot] if c == "PD-GaM" else None)
ax2.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)))
n_m = {"PD-GaM": 29, "3DGait": 16, "BMCLab": 8, "T-SDU-PD": 9}
ax2.set_yticks(yy); ax2.set_yticklabels([f"{c} ({n_m[c]})" for c in cohorts], fontsize=7.6)
ax2.set_xlabel("Within-participant alignment, A")
ax2.xaxis.grid(True, color="#eeeeee", lw=0.6); ax2.set_axisbelow(True)
ax2.legend(fontsize=7.0, loc="lower center", bbox_to_anchor=(0.55, 1.03), ncol=2, handlelength=1.0, columnspacing=0.8)
save(fig, "Figure3_decomposition")

# ---------------- Figure 4: published post-processing ----------------
sm = pd.read_csv(f"{R}/Z3_replication/summary_metrics.csv")
ops = [("M1_walk_ind", "Walk-level"), ("M2_subj_ind", "Pooled"),
       ("M3_walk_tc", "Walk + centring"), ("M4_walk_tc_qdiv", "Walk + centring\n+ operating point"),
       ("M5_subj_tc", "Pooled + centring"), ("M6_subj_tc_qdiv", "Pooled + centring\n+ operating point"),
       ("M7_shen_full", "Published chain")]
fig = plt.figure(figsize=(7.4, 3.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.75)
ax = fig.add_subplot(gs[0]); panel(ax, "a")
yy = np.arange(len(ops))[::-1]
for prot, col, off in [("SUBJ5", BLUE, 0.17), ("LOCO", ORANGE, -0.17)]:
    for yi, (m, lab) in zip(yy, ops):
        r = sm[(sm.protocol == prot) & (sm.method == m)].iloc[0]
        ax.barh(yi + off, r.mF1_present, height=0.32, color=col, edgecolor="white", lw=1,
                label=PROT[prot] if m == "M1_walk_ind" else None)
        ax.errorbar(r.mF1_present, yi + off, xerr=r.mF1_present_sd, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
ax.axhspan(-0.5, 4.5, color="#f4f5f7", zorder=0)
ax.text(0.685, 4.40, "shaded: transductive", fontsize=6.8, color=INK2, ha="right", va="bottom", style="italic")
for yi, (m, lab) in zip(yy, ops):
    if m in ("M4_walk_tc_qdiv", "M7_shen_full"):
        ax.text(-0.012, yi, "▸", ha="right", va="center", fontsize=8, color=INK, transform=ax.get_yaxis_transform())
ax.set_yticks(yy); ax.set_yticklabels([o[1] for o in ops], fontsize=7.4)
ax.set_xlabel("Macro-F1 (classes present)")
ax.set_xlim(0, 0.7); ax.set_ylim(-0.6, len(ops) - 0.4)
ax.legend(fontsize=7.0, loc="lower center", bbox_to_anchor=(0.55, 1.03), ncol=2, handlelength=1.0)
ax2 = fig.add_subplot(gs[1]); panel(ax2, "b")
rows = []
for prot in ["SUBJ5", "LOCO"]:
    m = z4[(z4.protocol == prot) & (z4.estimand == "Z3 acc M7 - M4, mixed participants")].iloc[0]
    h = z4[(z4.protocol == prot) & (z4.estimand == "Z3 acc M7 - M4, homogeneous participants")].iloc[0]
    rows.append((f"{'Grouped CV' if prot=='SUBJ5' else 'LOCO'}\nlabel-varying", m, ORANGE))
    rows.append((f"{'Grouped CV' if prot=='SUBJ5' else 'LOCO'}\nconstant label", h, BLUE))
yy = np.arange(len(rows))[::-1]
for yi, (lab, r, col) in zip(yy, rows):
    ax2.plot([r.ci_lo, r.ci_hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
    ax2.plot(r.estimate, yi, "o", color=col, ms=7, mec="white", mew=1.2)
ax2.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax2.set_yticks(yy); ax2.set_yticklabels([r[0] for r in rows], fontsize=7.4)
ax2.set_xlabel("Accuracy difference\n(published chain \u2212 comparator)")
ax2.xaxis.grid(True, color="#eeeeee", lw=0.6); ax2.set_axisbelow(True)
ax2.set_xlim(-0.22, 0.2)
save(fig, "Figure4_published_postprocessing")

# ---------------- Figure 5: all primary/secondary contrasts (forest) ----------------
lab = {
    "Z1 beta_mixed adj (cohort FE + log n), eligible cohorts": "Heterogeneity coefficient",
    "Z1 beta_mixed adj, excl 3DGait (post-hoc in Z1)": "Heterogeneity coefficient, excl. 3DGait†",
    "Z1 mean dacc homogeneous participants (subject - walk accuracy)": "Pooling effect, constant-label†",
    "Z2 alignment A (mixed participants, all cohorts)": "Alignment A",
    "Z2 alignment A, excl 3DGait": "Alignment A, excl. 3DGait†",
    "Z3 C3 mF1_present M7 - M4": "Published chain − comparator, macro-F1",
    "Z3 C3 mF1_present M7 - M4, excl 3DGait walks": "Macro-F1 contrast, excl. 3DGait†",
    "Z3 acc M7 - M4, mixed participants": "Published chain − comparator, label-varying acc.",
    "Z3 acc M7 - M4, mixed, excl 3DGait": "Label-varying acc. contrast, excl. 3DGait†",
    "Z3 acc M7 - M4, homogeneous participants": "Constant-label acc. contrast†",
}
order = list(lab.keys())
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
for ax, prot, letter in zip(axes, ["SUBJ5", "LOCO"], "ab"):
    panel(ax, letter)
    d = z4[z4.protocol == prot].set_index("estimand").loc[order].reset_index()
    yy = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(yy, d.iterrows()):
        prim = r.family == "primary"
        sig = (r.p_holm <= 0.05) if prim else (r.p_bh <= 0.05)
        col = BLUE if prim else GRAY
        ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=col, lw=2 if prim else 1.4, solid_capstyle="round")
        ax.plot(r.estimate, yi, "o" if prim else "s", ms=6 if prim else 5, mec=col, mew=1.3,
                color=col if sig else "white")
    ax.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(yy); ax.set_yticklabels([lab[e] for e in d.estimand], fontsize=7.2)
    ax.set_title(PROT[prot], fontsize=8.8, loc="left", color=INK)
    ax.xaxis.grid(True, color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("Estimate (95% cluster-bootstrap CI)")
fig.tight_layout()
save(fig, "FigureS2_all_contrasts")
print("figures written to", OUT)

# ---------------- Figure S1: semi-synthetic dose ----------------
s1 = pd.read_csv(f"{R}/../manuscript/tables/TableS1_SYNTHETIC_homogenization_dose.csv")
s1 = s1[s1["sample"] == "primary: all mixed"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, prot, letter in zip(axes, ["SUBJ5", "LOCO"], "ab"):
    panel(ax, letter)
    d = s1[s1.protocol == prot].sort_values("mf")
    for key, lab, col in [("L", "Loss L", INK), ("A", "Alignment A", ORANGE), ("L0", "Structural L₀", BLUE)]:
        ax.fill_between(d.mf, d[f"{key}_lo"], d[f"{key}_hi"], color=col, alpha=0.15, lw=0)
        ax.plot(d.mf, d[key], "-o", color=col, lw=2, ms=4, label=lab)
    obs = d[d.data_type.str.startswith("observed")].iloc[0]
    ax.axvline(obs.mf, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(obs.mf, ax.get_ylim()[1] if False else 0.19, " observed", fontsize=7, color=INK2, va="top")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_title(PROT[prot], fontsize=8.8, loc="left", color=INK)
    ax.set_xlabel("Minority-label fraction (synthetic → observed)")
    ax.yaxis.grid(True, color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("Participant-equal mean")
axes[0].legend(fontsize=7, loc="upper left")
save(fig, "FigureS1_synthetic_illustration")
