# make_figs.py -- CARE-PD manuscript v1: figures and tables from EXISTING result files only.
# No model training, no new inferential analysis. Reads results/{Z1,Z2,Z3,Z4,validated_v2,h4_pilot}.
import os, json, hashlib, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = __import__('os').environ['CAREPD_ROOT']+''
RES = R + '/results'
OUT = os.environ.get('MV1_OUT', R + '/manuscript_v1')
FIG, TAB = OUT + '/figures', OUT + '/tables'
assert not os.path.exists(OUT), 'manuscript_v1 already exists; refusing to overwrite'
os.makedirs(FIG); os.makedirs(TAB)

C_HOM, C_MIX, C_3 = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': INK2,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': 0.6, 'legend.frameon': False, 'savefig.dpi': 300,
    'figure.dpi': 110, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold'})
COH = ['3DGait', 'BMCLab', 'PD-GaM', 'T-SDU-PD']
PROTO = ['SUBJ5', 'LOCO']
log = []

def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(f'{FIG}/{name}.{ext}', bbox_inches='tight', facecolor='white')
    plt.close(fig); log.append(name)

def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)

# ---------------- data ----------------
pdl = {p: pd.read_csv(f'{RES}/Z1_confounder_analysis/participant_deltas_{p}.csv') for p in PROTO}
dec = pd.read_csv(f'{RES}/Z2_ceiling_analysis/observed_decomposition.csv')
byc = pd.read_csv(f'{RES}/Z2_ceiling_analysis/observed_by_cohort.csv')
bym = pd.read_csv(f'{RES}/Z2_ceiling_analysis/observed_by_model.csv')
syn = pd.read_csv(f'{RES}/Z2_ceiling_analysis/synthetic_homogenization_dose.csv')
z3s = pd.read_csv(f'{RES}/Z3_replication/summary_metrics.csv')
z3w = pd.read_csv(f'{RES}/Z3_replication/within_participant_bootstrap.csv')
z3c = pd.read_csv(f'{RES}/Z3_replication/contrasts_bootstrap.csv')
z4 = pd.read_csv(f'{RES}/Z4_synthesis/z4_unified_inference.csv')
h4 = pd.read_csv(f'{RES}/h4_pilot/absolute_scores_wide.csv')
sv2 = pd.read_csv(f'{RES}/validated_v2/summary_v2.csv', header=[0, 1], index_col=[0, 1, 2])

# ---------------- Table 1: cohort structure ----------------
d = pdl['SUBJ5']
rows = []
for c in COH:
    s = d[d.cohort == c]
    m = s[(s.n >= 2) & (s.mixed == 1)]; h = s[(s.n >= 2) & (s.mixed == 0)]
    rows.append(dict(cohort=c, participants=len(s), walks=int(s.n.sum()), walks_per_participant_median=float(s.n.median()),
                     walks_min=int(s.n.min()), walks_max=int(s.n.max()), single_walk=int((s.n < 2).sum()),
                     mixed=len(m), homogeneous=len(h), mixed_modal_share_mean=round(float(m.modal.mean()), 3) if len(m) else np.nan))
t1 = pd.DataFrame(rows)
tot = dict(cohort='Total', participants=int(t1.participants.sum()), walks=int(t1.walks.sum()), walks_per_participant_median=float(d.n.median()),
           walks_min=int(d.n.min()), walks_max=int(d.n.max()), single_walk=int(t1.single_walk.sum()), mixed=int(t1.mixed.sum()),
           homogeneous=int(t1.homogeneous.sum()), mixed_modal_share_mean=round(float(d[(d.n >= 2) & (d.mixed == 1)].modal.mean()), 3))
t1 = pd.concat([t1, pd.DataFrame([tot])], ignore_index=True)
t1.to_csv(f'{TAB}/Table1_cohort_structure.csv', index=False)

# ---------------- Table 2: walk-level baselines ----------------
rows = []
for (p, mdl, ind), r in sv2.iterrows():
    try:
        rows.append(dict(protocol=p, model=mdl, inductive=ind, mF1_present=r[('mF1_present', 'mean')],
                         mF1_present_sd=r[('mF1_present', 'std')], n_seeds=r[('mF1_present', 'count')],
                         QWK=r[('qwk', 'mean')], F1_class3=r[('F1_c3', 'mean')]))
    except Exception:
        pass
t2 = pd.DataFrame(rows).dropna(subset=['mF1_present'])
t2.to_csv(f'{TAB}/Table2_walk_level_baselines.csv', index=False)

# ---------------- Table 3: unified inference (Z4) ----------------
t3 = z4[['family', 'estimand', 'protocol', 'estimate', 'ci_lo', 'ci_hi', 'p_boot_two_sided', 'p_holm', 'p_bh']].copy()
t3.to_csv(f'{TAB}/Table3_unified_inference_Z4.csv', index=False)

# ---------------- Table 4: decomposition (Z2) ----------------
cols = ['protocol', 'sample', 'n_participants', 'a_w', 'a_s', 'M', 'a_w0', 'L', 'L_lo', 'L_hi', 'A', 'A_lo', 'A_hi', 'L0', 'L0_lo', 'L0_hi', 'U', 'CS', 'CS_lo', 'CS_hi', 'A_signflip_p']
dec[cols].to_csv(f'{TAB}/Table4_decomposition_Z2.csv', index=False)
pd.concat([byc[['protocol', 'cohort', 'n_participants', 'L', 'A', 'A_lo', 'A_hi', 'L0']],
           bym[['protocol', 'model', 'n_participants', 'L', 'A', 'A_lo', 'A_hi', 'L0']]]).to_csv(f'{TAB}/TableS2_decomposition_by_cohort_model.csv', index=False)

# ---------------- Table 5: Z3 methods ----------------
z3s.to_csv(f'{TAB}/Table5_Z3_postprocessing_metrics.csv', index=False)
z3c.to_csv(f'{TAB}/TableS3_Z3_contrasts_B1000.csv', index=False)
z3w.to_csv(f'{TAB}/TableS4_Z3_within_participant.csv', index=False)
# ---------------- Table 6: H4 ----------------
h4.to_csv(f'{TAB}/Table6_H4_negative_result.csv', index=False)
syn.to_csv(f'{TAB}/TableS1_SYNTHETIC_homogenization_dose.csv', index=False)

# ================= FIGURES =================
# Fig 1: label structure per cohort
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'width_ratios': [1, 1.3]})
y = np.arange(len(COH))[::-1]
r1 = t1.set_index('cohort').loc[COH]
ax[0].barh(y, r1.homogeneous, color=C_HOM, height=0.6, label='Label-homogeneous')
ax[0].barh(y, r1.mixed, left=r1.homogeneous + 0.4, color=C_MIX, height=0.6, label='Label-mixed')
for yi, (hh, mm, ss) in zip(y, zip(r1.homogeneous, r1.mixed, r1.single_walk)):
    ax[0].text(hh + mm + 1.2, yi, f'{hh} / {mm}' + (f'  (+{ss} single-walk)' if ss else ''), va='center', color=INK2, fontsize=7)
ax[0].set_yticks(y); ax[0].set_yticklabels(COH); ax[0].set_xlabel('Participants with ≥2 walks'); ax[0].set_xlim(0, 58)
ax[0].set_title('a  Participants by within-participant label structure', loc='left')
grid(ax[0], 'x')
rng = np.random.default_rng(0)
for yi, c in zip(y, COH):
    s = d[(d.cohort == c) & (d.n >= 2)]
    for mx, col in ((0, C_HOM), (1, C_MIX)):
        ss = s[s.mixed == mx]
        ax[1].scatter(ss.n, yi + (0.14 if mx else -0.14) + rng.uniform(-0.07, 0.07, len(ss)), s=12, color=col, edgecolor='white', lw=0.5, zorder=3)
ax[1].set_xscale('log'); ax[1].set_yticks(y); ax[1].set_yticklabels(COH)
ax[1].set_xlabel('Walks per participant (log scale)'); ax[1].set_title('b  Walks per participant', loc='left'); grid(ax[1], 'x')
ax[1].scatter([], [], color=C_HOM, s=12, label='Label-homogeneous'); ax[1].scatter([], [], color=C_MIX, s=12, label='Label-mixed'); ax[1].legend(loc='upper right', fontsize=7)
fig.tight_layout(); save(fig, 'Fig1_cohort_label_structure')

# Fig 2: Z1 participant-level aggregation effect
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for a, p in zip(ax, PROTO):
    s = pdl[p][pdl[p].n >= 2]
    for i, c in enumerate(COH):
        for mx, col, off in ((0, C_HOM, -0.18), (1, C_MIX, 0.18)):
            v = s[(s.cohort == c) & (s.mixed == mx)].dacc.values
            if len(v) == 0: continue
            a.scatter(i + off + rng.uniform(-0.07, 0.07, len(v)), v, s=9, color=col, alpha=0.75, edgecolor='white', lw=0.4, zorder=3)
            a.plot([i + off - 0.12, i + off + 0.12], [v.mean()] * 2, color=INK, lw=1.6, zorder=4)
            a.text(i + off, -0.62, f'n={len(v)}', ha='center', fontsize=6, color=INK2)
    a.axhline(0, color=INK2, lw=0.6)
    a.set_xticks(range(len(COH))); a.set_xticklabels(COH)
    b = z4[(z4.estimand.str.startswith('Z1 beta_mixed adj (cohort')) & (z4.protocol == p)].iloc[0]
    a.set_title(f'{"a" if p=="SUBJ5" else "b"}  {p}', loc='left')
    a.text(0.02, 0.97, f'adjusted β = {b.estimate:.3f} [{b.ci_lo:.3f}, {b.ci_hi:.3f}]\np$_{{Holm}}$ = {b.p_holm:.3f}', transform=a.transAxes, va='top', fontsize=6.8, color=INK)
    grid(a); a.set_ylim(-0.67, 0.45)
ax[0].set_ylabel('Δ accuracy (subject-level − walk-level)')
ax[1].scatter([], [], color=C_HOM, s=12, label='Label-homogeneous'); ax[1].scatter([], [], color=C_MIX, s=12, label='Label-mixed')
ax[1].plot([], [], color=INK, lw=1.6, label='Group mean'); ax[1].legend(loc='upper right', fontsize=7)
fig.tight_layout(); save(fig, 'Fig2_Z1_aggregation_effect_by_participant')

# Fig 3: Z2 decomposition
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={'width_ratios': [1, 1.25]})
q = [('a_w', 'Walk-level accuracy $a_w$'), ('a_w0', 'Permutation null $a_w^0$'), ('M', 'Modal-label ceiling $M$'), ('a_s', 'Subject-level accuracy $a_s$')]
qc = {'a_w': C_MIX, 'a_w0': INK2, 'M': C_3, 'a_s': C_HOM}
for j, p in enumerate(PROTO):
    r = dec[(dec.protocol == p) & (dec['sample'].str.startswith('primary'))].iloc[0]
    for k, (key, lab) in enumerate(q):
        yv = j * 5 + (3 - k)
        ax[0].errorbar(r[key], yv, xerr=[[r[key] - r[key + '_lo']], [r[key + '_hi'] - r[key]]], fmt='o', ms=4.5, color=qc[key], ecolor=qc[key], elinewidth=1.2, capsize=0)
        ax[0].text(0.79, yv, f'{r[key]:.3f}', va='center', fontsize=6.5, color=INK2)
    ax[0].text(0.31, j * 5 + 4.0, f'{p} (n = {int(r.n_participants)})', fontsize=6.8, color=INK, fontweight='bold')
ax[0].set_yticks([j * 5 + (3 - k) for j in range(2) for k in range(4)]); ax[0].set_yticklabels([lab for _ in range(2) for _, lab in q], fontsize=6.6)
ax[0].set_xlim(0.30, 0.84); ax[0].set_ylim(-0.7, 9.6); ax[0].set_xlabel('Accuracy (label-mixed participants, participant-equal)')
ax[0].set_title('a  Accuracy terms with 95% CI', loc='left'); grid(ax[0], 'x')
rowsA = []
for p in PROTO:
    for c in COH:
        r = byc[(byc.protocol == p) & (byc.cohort == c)].iloc[0]; rowsA.append((p, f'{c} (n={int(r.n_participants)})', r.A, r.A_lo, r.A_hi))
    for m in ['speed_LR', 'bio_LR', 'bio_HGB', 'magf_focal']:
        r = bym[(bym.protocol == p) & (bym.model == m)].iloc[0]; rowsA.append((p, f'model: {m}', r.A, r.A_lo, r.A_hi))
labs = sorted(set(x[1] for x in rowsA), key=lambda s: [x[1] for x in rowsA].index(s))
for i, lab in enumerate(labs):
    for p, col, off in (('SUBJ5', C_MIX, 0.15), ('LOCO', C_HOM, -0.15)):
        e = [x for x in rowsA if x[0] == p and x[1] == lab][0]
        yy = len(labs) - 1 - i + off
        ax[1].errorbar(e[2], yy, xerr=[[e[2] - e[3]], [e[4] - e[2]]], fmt='o', ms=3.8, color=col, elinewidth=1.1, capsize=0, label=p if i == 0 else None)
ax[1].axvline(0, color=INK2, lw=0.6); ax[1].axhline(3.5, color=GRID, lw=0.8)
ax[1].set_yticks(range(len(labs))); ax[1].set_yticklabels(labs[::-1], fontsize=6.6)
ax[1].set_xlabel('Alignment A (95% CI)'); ax[1].set_title('b  Alignment A by cohort and model', loc='left')
ax[1].legend(loc='lower right', fontsize=7); grid(ax[1], 'x')
fig.tight_layout(); save(fig, 'Fig3_Z2_ceiling_alignment_decomposition')

# Fig 4: Z3
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={'width_ratios': [1.5, 1]})
M = ['M1_walk_ind', 'M2_subj_ind', 'M3_walk_tc', 'M4_walk_tc_qdiv', 'M5_subj_tc', 'M6_subj_tc_qdiv', 'M7_shen_full']
ML = ['M1\nwalk', 'M2\nsubject', 'M3\nwalk+c', 'M4\nwalk+c+q', 'M5\nsubj+c', 'M6\nsubj+c+q', 'M7\nfull PP']
x = np.arange(len(M))
for p, col, off in (('SUBJ5', C_MIX, -0.19), ('LOCO', C_HOM, 0.19)):
    s = z3s[z3s.protocol == p].set_index('method').loc[M]
    ax[0].bar(x + off, s.mF1_present, width=0.36, color=col, label=p, edgecolor='white', lw=0.6)
    ax[0].errorbar(x + off, s.mF1_present, yerr=s.mF1_present_sd, fmt='none', ecolor=INK, elinewidth=0.8)
ax[0].axvspan(1.5, 6.5, color='#f2f1ee', zorder=0); ax[0].text(4, 0.665, 'transductive (test-fold centering)', ha='center', fontsize=6.5, color=INK2)
ax[0].text(0.5, 0.665, 'inductive', ha='center', fontsize=6.5, color=INK2)
ax[0].set_xticks(x); ax[0].set_xticklabels(ML, fontsize=5.9); ax[0].set_ylim(0, 0.70); ax[0].set_ylabel('Macro-F1, present classes (mean ± SD)')
ax[0].set_title('a  Post-processing variants on identical posteriors', loc='left'); ax[0].legend(loc='upper right', fontsize=7, bbox_to_anchor=(1.0, 0.94)); grid(ax[0])
ys = []
for k, (p, g) in enumerate([('SUBJ5', 'mixed'), ('SUBJ5', 'homogeneous'), ('LOCO', 'mixed'), ('LOCO', 'homogeneous')]):
    r = z3w[(z3w.protocol == p) & (z3w.group == g) & (z3w.quantity == 'acc M7-M4 (participant-equal)')].iloc[0]
    yy = 3 - k
    ax[1].errorbar(r.est, yy, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt='o', ms=4.5, color=C_MIX if g == 'mixed' else C_HOM, elinewidth=1.2)
    ax[1].text(0.19, yy, f'{r.est:+.3f}', va='center', fontsize=6.6, color=INK2); ys.append(f'{p}, label-{g}')
ax[1].axvline(0, color=INK2, lw=0.6); ax[1].set_yticks(range(4)); ax[1].set_yticklabels(ys[::-1], fontsize=6.8)
ax[1].set_xlim(-0.22, 0.25); ax[1].set_xlabel('Δ accuracy, M7 − M4 (95% CI)'); ax[1].set_title('b  M7 − M4 by label structure', loc='left'); grid(ax[1], 'x')
fig.tight_layout(); save(fig, 'Fig4_Z3_challenge_postprocessing')

# Fig 5: unified forest plot
nice = {
 'Z1 beta_mixed adj (cohort FE + log n), eligible cohorts': 'Z1 adjusted β (mixed vs homogeneous, Δacc)',
 'Z1 beta_mixed adj, excl 3DGait (post-hoc in Z1)': 'Z1 adjusted β, excluding 3DGait',
 'Z1 mean dacc homogeneous participants (subject - walk accuracy)': 'Z1 Δacc in homogeneous participants',
 'Z2 alignment A (mixed participants, all cohorts)': 'Z2 alignment A',
 'Z2 alignment A, excl 3DGait': 'Z2 alignment A, excluding 3DGait',
 'Z3 C3 mF1_present M7 - M4': 'Z3 macro-F1, M7 − M4',
 'Z3 C3 mF1_present M7 - M4, excl 3DGait walks': 'Z3 macro-F1, M7 − M4, excluding 3DGait',
 'Z3 acc M7 - M4, mixed participants': 'Z3 accuracy M7 − M4, mixed',
 'Z3 acc M7 - M4, mixed, excl 3DGait': 'Z3 accuracy M7 − M4, mixed, excl. 3DGait',
 'Z3 acc M7 - M4, homogeneous participants': 'Z3 accuracy M7 − M4, homogeneous'}
order = list(nice.keys())
fig, ax = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
for a, p in zip(ax, PROTO):
    s = z4[z4.protocol == p].set_index('estimand').loc[order]
    for i, (est, r) in enumerate(s.iterrows()):
        yy = len(order) - 1 - i; prim = r.family == 'primary'
        sig = (r.p_holm <= 0.05) if prim else (r.p_bh <= 0.05)
        col = C_MIX if prim else C_HOM
        a.errorbar(r.estimate, yy, xerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt='o' if sig else 'o', ms=4.2,
                   mfc=col if sig else 'white', mec=col, color=col, elinewidth=1.1)
        a.text(0.33, yy, (f'p$_{{Holm}}$={r.p_holm:.3f}' if prim else f'q$_{{BH}}$={r.p_bh:.3f}'), va='center', fontsize=6.2, color=INK2)
    a.axvline(0, color=INK2, lw=0.6); a.set_xlim(-0.22, 0.45); a.set_title(('a  ' if p == 'SUBJ5' else 'b  ') + p, loc='left'); grid(a, 'x')
    a.set_xlabel('Estimate (95% cluster-bootstrap CI)')
ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([nice[k] for k in order][::-1], fontsize=6.6)
ax[1].errorbar([], [], fmt='o', color=C_MIX, label='Primary family (Holm, 8 tests)'); ax[1].errorbar([], [], fmt='o', color=C_HOM, label='Secondary family (BH, 12 tests)')
ax[1].errorbar([], [], fmt='o', mfc='white', mec=INK2, color=INK2, label='Not significant after correction')
fig.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, 'Fig5_unified_inference_forest')

# Fig S1: SYNTHETIC dose-response (illustration only)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for a, p in zip(ax, PROTO):
    s = syn[(syn.protocol == p) & (syn['sample'].str.startswith('primary'))].sort_values('dose_t')
    for key, col, lab in (('L', INK, 'Loss L'), ('A', C_MIX, 'Alignment A'), ('L0', C_HOM, 'Structural L$_0$')):
        a.plot(s.mf, s[key], color=col, lw=2, marker='o', ms=4, label=lab)
        a.fill_between(s.mf, s[key + '_lo'], s[key + '_hi'], color=col, alpha=0.12, lw=0)
    a.axhline(0, color=INK2, lw=0.6); a.set_xlabel('Minority-label fraction')
    a.set_title(('a  ' if p == 'SUBJ5' else 'b  ') + p, loc='left'); grid(a)
ax[0].set_ylabel('Accuracy difference'); ax[1].legend(loc='upper left', fontsize=7)
fig.suptitle('SEMI-SYNTHETIC illustration: points left of the last are synthetic label homogenizations; the last point is observed', fontsize=7.2, color=INK2, y=1.02)
fig.tight_layout(); save(fig, 'FigS1_SYNTHETIC_homogenization_dose')

man = []
for root in (FIG, TAB):
    for f in sorted(os.listdir(root)):
        b = open(f'{root}/{f}', 'rb').read(); man.append((root.split('/')[-1] + '/' + f, len(b), hashlib.sha256(b).hexdigest()))
pd.DataFrame(man, columns=['path', 'bytes', 'sha256']).to_csv(f'{OUT}/figures_tables_manifest_sha256.csv', index=False)
print('FIGS', log); print('N files', len(man))
print(t1.to_string(index=False)); print(t2.round(3).to_string(index=False))
