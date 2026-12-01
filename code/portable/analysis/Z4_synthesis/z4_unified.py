"""Z4: unified re-analysis of the Z1-Z3 primary estimands with ONE inference engine.
Engine: participant-cluster bootstrap stratified by cohort, B=2000, seed 20261015; seeds/models averaged within
participant (Z1/Z2) or within replicate (Z3), never treated as independent. Two-sided bootstrap p-values;
Holm (FWER) and Benjamini-Hochberg (FDR) over a pre-declared primary family of 8 tests; BH over a secondary family.
Reads Z1-Z3 output files read-only; writes only to results/Z4_synthesis/. No training, no tuning."""
import os, json, numpy as np, pandas as pd
R = __import__('os').environ['CAREPD_ROOT']+'/results'; OUT = R + '/Z4_synthesis'; os.makedirs(OUT, exist_ok=False)
B = 2000; SEED = 20261015; ELIG = ['3DGait', 'BMCLab', 'T-SDU-PD']
ix = pd.read_csv(R + '/validated_v2/oof/index_v2.csv'); y = ix.y.values; uid = ix.uid.values; coh = ix.cohort.values
Z3 = np.load(R + '/Z3_replication/predicted_labels_PRIVATE.npz')

def ols_beta(d):
    X = [np.ones(len(d)), d.mixed.values.astype(float), d.logn.values]
    for c in sorted(d.cohort.unique())[1:]: X.append((d.cohort == c).values.astype(float))
    return np.linalg.lstsq(np.column_stack(X), d.dacc.values, rcond=None)[0][1]
def mf1(yt, yp):
    C = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4); tp = np.diag(C); s = C.sum(1); p = C.sum(0)
    f = np.where(s + p > 0, 2 * tp / np.maximum(s + p, 1), 0.0); return f[s > 0].mean()

def boot_units(units, cohorts, stat, rng):
    """units: array of participant ids; cohorts: their cohort; stat(sel_ids)->float. Returns observed, draws."""
    obs = stat(units); G = [units[cohorts == c] for c in np.unique(cohorts)]; dr = []
    for _ in range(B):
        sel = np.concatenate([rng.choice(g, len(g)) for g in G])
        try: dr.append(stat(sel))
        except Exception: dr.append(np.nan)
    return obs, np.array(dr, float)

def summarize(name, proto, family, obs, dr, note=''):
    dr = dr[~np.isnan(dr)]; lo, hi = np.percentile(dr, [2.5, 97.5])
    p = min(1.0, 2 * min((dr <= 0).mean(), (dr >= 0).mean())); p = max(p, 1.0 / len(dr))
    return dict(family=family, estimand=name, protocol=proto, estimate=obs, ci_lo=lo, ci_hi=hi, p_boot_two_sided=p, n_boot=len(dr), note=note)

rows = []
walks_of = {u: np.where(uid == u)[0] for u in np.unique(uid)}
for proto in ['SUBJ5', 'LOCO']:
    rng = np.random.default_rng(SEED)
    d1 = pd.read_csv(f'{R}/Z1_confounder_analysis/participant_deltas_{proto}.csv', index_col=0); d1 = d1[d1.n >= 2]
    d2 = pd.read_csv(f'{R}/Z2_ceiling_analysis/observed_participant_terms_{proto}.csv', index_col=0); d2 = d2[d2.n >= 2]
    # ---- Z1: adjusted beta (eligible cohorts) ----
    for fam, sub, tag in [('primary', d1[d1.cohort.isin(ELIG)], 'Z1 beta_mixed adj (cohort FE + log n), eligible cohorts'),
                          ('secondary', d1[d1.cohort.isin(['BMCLab', 'T-SDU-PD'])], 'Z1 beta_mixed adj, excl 3DGait (post-hoc in Z1)')]:
        u = sub.index.values; obs, dr = boot_units(u, sub.cohort.values, lambda s, sub=sub: ols_beta(sub.loc[s]), rng)
        rows.append(summarize(tag, proto, fam, obs, dr))
    h = d1[d1.cohort.isin(ELIG) & (d1.mixed == 0)]
    obs, dr = boot_units(h.index.values, h.cohort.values, lambda s, h=h: h.loc[s].dacc.mean(), rng)
    rows.append(summarize('Z1 mean dacc homogeneous participants (subject - walk accuracy)', proto, 'secondary', obs, dr))
    # ---- Z2: alignment A in mixed participants ----
    for fam, sub, tag in [('primary', d2[d2.mixed == 1], 'Z2 alignment A (mixed participants, all cohorts)'),
                          ('secondary', d2[(d2.mixed == 1) & (d2.cohort != '3DGait')], 'Z2 alignment A, excl 3DGait')]:
        obs, dr = boot_units(sub.index.values, sub.cohort.values, lambda s, sub=sub: sub.loc[s].A.mean(), rng)
        rows.append(summarize(tag, proto, fam, obs, dr))
    # ---- Z3: M7 (Shen post-processing) vs M4 (transductive walk + same op-point) ----
    P = {m: [Z3[f'{proto}_s{s}_{m}'] for s in range(5)] for m in ['M4_walk_tc_qdiv', 'M7_shen_full']}
    for fam, keep, tag in [('primary', np.ones(len(y), bool), 'Z3 C3 mF1_present M7 - M4'),
                           ('secondary', coh != '3DGait', 'Z3 C3 mF1_present M7 - M4, excl 3DGait walks')]:
        U = np.unique(uid[keep]); Uc = pd.Series(coh, index=uid).groupby(level=0).first().reindex(U).values
        def st(sel):
            wi = np.concatenate([walks_of[u] for u in sel]); yt = y[wi]
            return np.mean([mf1(yt, P['M7_shen_full'][k][wi]) - mf1(yt, P['M4_walk_tc_qdiv'][k][wi]) for k in range(5)])
        obs, dr = boot_units(U, Uc, st, rng); rows.append(summarize(tag, proto, fam, obs, dr))
    # participant-equal accuracy difference by group
    pacc = {m: pd.Series({u: np.mean([(P[m][k][walks_of[u]] == y[walks_of[u]]).mean() for k in range(5)]) for u in walks_of}) for m in P}
    diff = (pacc['M7_shen_full'] - pacc['M4_walk_tc_qdiv'])
    meta = d2[['cohort', 'mixed']]
    for fam, sub, tag in [('primary', meta[meta.mixed == 1], 'Z3 acc M7 - M4, mixed participants'),
                          ('secondary', meta[(meta.mixed == 1) & (meta.cohort != '3DGait')], 'Z3 acc M7 - M4, mixed, excl 3DGait'),
                          ('secondary', meta[meta.mixed == 0], 'Z3 acc M7 - M4, homogeneous participants')]:
        obs, dr = boot_units(sub.index.values, sub.cohort.values, lambda s: diff.loc[s].mean(), rng)
        rows.append(summarize(tag, proto, fam, obs, dr))

res = pd.DataFrame(rows)
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj
def bh(p):
    o = np.argsort(p)[::-1]; m = len(p); adj = np.empty(m); run = 1
    for r, i in enumerate(o): run = min(run, p[i] * m / (m - r)); adj[i] = run
    return adj
res['p_holm'] = np.nan; res['p_bh'] = np.nan
for fam in ['primary', 'secondary']:
    mk = res.family == fam; p = res.loc[mk, 'p_boot_two_sided'].values
    res.loc[mk, 'p_bh'] = bh(p)
    if fam == 'primary': res.loc[mk, 'p_holm'] = holm(p)
res['n_family'] = res.family.map(res.family.value_counts())
res.to_csv(OUT + '/z4_unified_inference.csv', index=False)
prim = res[res.family == 'primary']
summary = dict(B=B, seed=SEED, n_primary=int(len(prim)), primary_holm_sig=int((prim.p_holm < 0.05).sum()),
               primary_bh_sig=int((prim.p_bh < 0.05).sum()),
               per_test={f"{r.estimand} | {r.protocol}": dict(est=round(r.estimate, 4), ci=[round(r.ci_lo, 4), round(r.ci_hi, 4)],
                         p=round(r.p_boot_two_sided, 4), p_holm=round(r.p_holm, 4), p_bh=round(r.p_bh, 4)) for r in prim.itertuples()})
json.dump(summary, open(OUT + '/z4_summary.json', 'w'), indent=2)
pd.set_option('display.width', 250); print(res.drop(columns=['note']).round(4).to_string())
