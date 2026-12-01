"""Z1: confounder-controlled label-heterogeneity analysis (plan: Z1_analysis_plan.md, frozen).
Read-only use of results/validated_v2/oof. Outputs to results/Z1_confounder_analysis/.
No model training."""
import os, json, hashlib, sys
import numpy as np, pandas as pd

R = os.environ.get('Z1_ROOT', __import__('os').environ['CAREPD_ROOT']+'')
O = R + '/results/validated_v2/oof'
OUT = R + '/results/Z1_confounder_analysis'
B = int(os.environ.get('Z1_B', 2000))
SEED = 20261014
PRIMARY = {'SUBJ5': {'speed_LR': range(5), 'bio_LR': range(3), 'bio_HGB': range(5), 'magf_focal': range(5)},
           'LOCO': {'speed_LR': [0], 'bio_LR': [0], 'bio_HGB': [0], 'magf_focal': range(5)}}
TC = {'SUBJ5': range(5), 'LOCO': range(5)}
MIN_GROUP = 4

# ---------- plan freeze check ----------
plan = OUT + '/Z1_analysis_plan.md'
freeze = open(OUT + '/PLAN_FREEZE.txt').read()
h = hashlib.sha256(open(plan, 'rb').read()).hexdigest()
assert h in freeze, 'plan changed after freeze'

ix = pd.read_csv(O + '/index_v2.csv')
y = ix.y.values
uid = ix.uid.values
uids, inv = np.unique(uid, return_inverse=True)

def per_participant(P):
    """Return per-participant acc_walk, acc_subj, mae_walk, mae_subj."""
    pw = P.argmax(1)
    S = np.zeros((len(uids), P.shape[1]))
    np.add.at(S, inv, P)
    ps = S.argmax(1)[inv]
    df = pd.DataFrame({'u': inv, 'cw': pw == y, 'cs': ps == y,
                       'aw': np.abs(pw - y), 'as': np.abs(ps - y)})
    g = df.groupby('u').mean()
    return g['cw'].values, g['cs'].values, g['aw'].values, g['as'].values

def model_delta(proto, model, seeds):
    accs, maes, aw_l, as_l = [], [], [], []
    for s in seeds:
        P = np.load(f'{O}/{proto}_{model}_s{s}.npz')['P']
        assert P.shape[0] == len(y)
        cw, cs, aw, a_s = per_participant(P)
        accs.append(cs - cw); maes.append(a_s - aw); aw_l.append(cw); as_l.append(cs)
    return (np.mean(accs, 0), np.mean(maes, 0), np.mean(aw_l, 0), np.mean(as_l, 0))

# participant table
pt = ix.groupby('uid').agg(cohort=('cohort', 'first'), n=('y', 'size'), k=('y', 'nunique'),
                           modal=('y', lambda v: v.value_counts().iloc[0] / len(v))).reindex(uids)
pt['mixed'] = (pt.k > 1).astype(int)
pt['mf'] = 1 - pt.modal
pt['logn'] = np.log(pt.n)

def build(proto, models, add_tc=False):
    d = pt.copy()
    dl, dm, aw, as_ = [], [], [], []
    per_model = {}
    for m, seeds in models.items():
        a, b, c, e = model_delta(proto, m, seeds)
        per_model[m] = a
        dl.append(a); dm.append(b); aw.append(c); as_.append(e)
    if add_tc:
        a, b, c, e = model_delta(proto, 'magf_focal_tc', TC[proto])
        per_model['magf_focal_tc'] = a
        dl.append(a); dm.append(b); aw.append(c); as_.append(e)
    d['dacc'] = np.mean(dl, 0); d['dmae'] = np.mean(dm, 0)
    d['acc_walk'] = np.mean(aw, 0); d['acc_subj'] = np.mean(as_, 0)
    for m, a in per_model.items():
        d['dacc_' + m] = a
    return d

# ---------- estimators ----------
def ols(d, yc, xc, w=None):
    """OLS with cohort FE; returns coef of xc and HC3 SE."""
    if d[xc].nunique() < 2:
        raise ValueError('exposure constant')
    X =[np.ones(len(d)), d[xc].values.astype(float), d['logn'].values]
    for c in sorted(d.cohort.unique())[1:]:
        X.append((d.cohort == c).values.astype(float))
    X = np.column_stack(X); Y = d[yc].values
    W = np.ones(len(d)) if w is None else w
    sw = np.sqrt(W)
    Xw, Yw = X * sw[:, None], Y * sw
    XtX = np.linalg.pinv(Xw.T @ Xw)
    beta = XtX @ Xw.T @ Yw
    r = Yw - Xw @ beta
    hdiag = np.einsum('ij,jk,ik->i', Xw, XtX, Xw)
    meat = (Xw * (r / np.clip(1 - hdiag, 1e-6, None))[:, None] ** 2).T @ Xw
    V = XtX @ meat @ XtX
    return beta[1], np.sqrt(V[1, 1])

def boot_strat(d, fn, rng, B=B):
    vals = []
    groups = [g.index.values for _, g in d.groupby('cohort')]
    for _ in range(B):
        idx = np.concatenate([rng.choice(gi, len(gi), replace=True) for gi in groups])
        bd = d.loc[idx]
        try:
            v = fn(bd)
        except Exception:
            v = np.nan
        vals.append(v)
    vals = np.array(vals, float)
    return np.nanpercentile(vals, [2.5, 97.5]), np.isnan(vals).mean()

def unadj(d, yc='dacc'):
    return d.loc[d.mixed == 1, yc].mean() - d.loc[d.mixed == 0, yc].mean()

def hedges_g(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    g = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
    return g * (1 - 3 / (4 * (na + nb) - 9))

def match_att(d, yc='dacc', cal=0.5):
    diffs, unmatched = [], 0
    for c, g in d.groupby('cohort'):
        h = g[g.mixed == 0]; mx = g[g.mixed == 1]
        if len(h) == 0:
            unmatched += len(mx); continue
        for _, r in mx.iterrows():
            dist = np.abs(h.logn.values - r.logn)
            j = dist.argmin()
            if dist[j] <= cal:
                diffs.append(r[yc] - h[yc].values[j])
            else:
                unmatched += 1
    return (np.mean(diffs) if diffs else np.nan), unmatched, len(diffs)

def strat_est(d, yc='dacc'):
    num = den = 0.0
    for (c, s), g in d.assign(st=np.floor(np.log2(d.n))).groupby(['cohort', 'st']):
        a = g[g.mixed == 1][yc]; b = g[g.mixed == 0][yc]
        if len(a) and len(b):
            num += len(a) * (a.mean() - b.mean()); den += len(a)
    return num / den if den else np.nan

def pooled_sd(d, yc='dacc'):
    r = d[yc] - d.groupby('cohort')[yc].transform('mean')
    return r.std(ddof=1)

def perm_test(d, yc, rng, n=2000):
    obs, _ = ols(d, yc, 'mixed')
    cnt = 0
    for _ in range(n):
        dd = d.copy()
        dd['mixed'] = dd.groupby('cohort').mixed.transform(lambda v: rng.permutation(v.values))
        b, _ = ols(dd, yc, 'mixed')
        cnt += b <= obs
    return (cnt + 1) / (n + 1)  # one-sided, H1: beta<0

# ---------- run ----------
res = {}
rows_desc, rows_main, rows_coh, rows_sens = [], [], [], []
for proto in ['SUBJ5', 'LOCO']:
    rng = np.random.default_rng(SEED)
    d_all = build(proto, PRIMARY[proto])
    d_all.to_csv(f'{OUT}/participant_deltas_{proto}.csv')
    d2 = d_all[d_all.n >= 2]
    # descriptives (all cohorts)
    for (c, m), g in d2.groupby(['cohort', 'mixed']):
        rows_desc.append(dict(protocol=proto, cohort=c, mixed=m, n_participants=len(g), walks_total=int(g.n.sum()),
                              walks_median=float(g.n.median()), acc_walk=g.acc_walk.mean(), acc_subj=g.acc_subj.mean(),
                              dacc_mean=g.dacc.mean(), dacc_sd=g.dacc.std(ddof=1) if len(g) > 1 else np.nan,
                              dmae_mean=g.dmae.mean()))
    cnt = d2.groupby(['cohort', 'mixed']).size().unstack(fill_value=0)
    elig = [c for c in cnt.index if cnt.loc[c].get(0, 0) >= MIN_GROUP and cnt.loc[c].get(1, 0) >= MIN_GROUP]
    d = d2[d2.cohort.isin(elig)].copy()
    sd = pooled_sd(d)
    # B unadjusted
    u = unadj(d); uci, _ = boot_strat(d, unadj, rng)
    # C primary
    bP, seP = ols(d, 'dacc', 'mixed')
    bci, bfail = boot_strat(d, lambda x: ols(x, 'dacc', 'mixed')[0], rng)
    # E matching
    att, unm, nm = match_att(d)
    aci, _ = boot_strat(d, lambda x: match_att(x)[0], rng)
    # F stratification
    st = strat_est(d); sci, _ = boot_strat(d, strat_est, rng)
    # G7 permutation
    p_perm = perm_test(d, 'dacc', rng)
    main = dict(protocol=proto, eligible_cohorts=';'.join(elig), n_participants=len(d),
                n_mixed=int(d.mixed.sum()), n_homog=int((d.mixed == 0).sum()),
                unadj_diff=u, unadj_lo=uci[0], unadj_hi=uci[1],
                beta_adj=bP, beta_lo=bci[0], beta_hi=bci[1], beta_hc3_lo=bP - 1.96 * seP, beta_hc3_hi=bP + 1.96 * seP,
                beta_std=bP / sd, boot_fail_frac=bfail, perm_p_one_sided=p_perm,
                match_att=att, match_lo=aci[0], match_hi=aci[1], match_n=nm, match_unmatched=unm,
                strat_est=st, strat_lo=sci[0], strat_hi=sci[1], pooled_within_sd=sd)
    rows_main.append(main)
    # D within-cohort
    for c in sorted(d2.cohort.unique()):
        g = d2[d2.cohort == c]
        a = g[g.mixed == 1].dacc; b = g[g.mixed == 0].dacc
        row = dict(protocol=proto, cohort=c, n_mixed=len(a), n_homog=len(b), eligible=c in elig)
        if c in elig:
            fn = lambda x: x[x.mixed == 1].dacc.mean() - x[x.mixed == 0].dacc.mean()
            ci, _ = boot_strat(g, fn, rng)
            Xg = g.assign(cohort='x')
            bw, sew = ols(Xg, 'dacc', 'mixed')
            ciw, _ = boot_strat(Xg, lambda x: ols(x, 'dacc', 'mixed')[0], rng)
            row.update(diff=a.mean() - b.mean(), diff_lo=ci[0], diff_hi=ci[1], hedges_g=hedges_g(a, b),
                       beta_logn_adj=bw, beta_logn_lo=ciw[0], beta_logn_hi=ciw[1],
                       walks_median_mixed=g[g.mixed == 1].n.median(), walks_median_homog=g[g.mixed == 0].n.median())
        else:
            row.update(note='not eligible (positivity): no heterogeneity estimate')
        rows_coh.append(row)
    # G sensitivities
    def add(name, est, ci, extra=''):
        rows_sens.append(dict(protocol=proto, analysis=name, estimate=est, lo=ci[0], hi=ci[1], note=extra))
    b1, _ = ols(d, 'dacc', 'mixed', w=d.n.values.astype(float))
    add('G1 walk-weighted OLS', b1, boot_strat(d, lambda x: ols(x, 'dacc', 'mixed', w=x.n.values.astype(float))[0], rng)[0])
    b2, _ = ols(d, 'dacc', 'mf')
    add('G2 continuous minority fraction (coef per unit mf)', b2, boot_strat(d, lambda x: ols(x, 'dacc', 'mf')[0], rng)[0])
    b3, _ = ols(d, 'dmae', 'mixed')
    add('G3 outcome dMAE (positive = aggregation worse)', b3, boot_strat(d, lambda x: ols(x, 'dmae', 'mixed')[0], rng)[0])
    for m in PRIMARY[proto]:
        bm, _ = ols(d, 'dacc_' + m, 'mixed')
        add(f'G4 model {m}', bm, boot_strat(d, lambda x, m=m: ols(x, 'dacc_' + m, 'mixed')[0], rng)[0])
    dtc = build(proto, PRIMARY[proto], add_tc=True)
    dtc = dtc[(dtc.n >= 2) & dtc.cohort.isin(elig)]
    b5, _ = ols(dtc, 'dacc', 'mixed')
    add('G5 incl. magf_focal_tc', b5, boot_strat(dtc, lambda x: ols(x, 'dacc', 'mixed')[0], rng)[0])
    b6, _ = ols(d2, 'dacc', 'mixed')
    add('G6 all cohorts incl. PD-GaM (cohort FE)', b6, boot_strat(d2, lambda x: ols(x, 'dacc', 'mixed')[0], rng)[0],
        'PD-GaM has 1 homogeneous participant; contributes ~no contrast')
    # homogeneous / mixed absolute effects (secondary, adjusted means not modelled; raw means with CI)
    for m in [0, 1]:
        dm = d[d.mixed == m]
        ci, _ = boot_strat(dm, lambda x: x.dacc.mean(), rng)
        add(f'S mean dacc in {"mixed" if m else "homogeneous"} (eligible cohorts)', dm.dacc.mean(), ci)
    res[proto] = main

pd.DataFrame(rows_desc).to_csv(OUT + '/descriptives.csv', index=False)
pd.DataFrame(rows_main).to_csv(OUT + '/primary_results.csv', index=False)
pd.DataFrame(rows_coh).to_csv(OUT + '/within_cohort.csv', index=False)
pd.DataFrame(rows_sens).to_csv(OUT + '/sensitivity.csv', index=False)

# ---------- decision rule (as frozen) ----------
coh = pd.DataFrame(rows_coh)
def sig_neg(lo, hi): return hi < 0
def sig_pos(lo, hi): return lo > 0
M = {r['protocol']: r for r in rows_main}
i_ = all(M[p]['beta_adj'] < 0 and sig_neg(M[p]['beta_lo'], M[p]['beta_hi']) for p in M)
ii = all(M[p]['beta_adj'] <= -0.05 for p in M)
def me_ok(p):
    return (sig_neg(M[p]['match_lo'], M[p]['match_hi']) or sig_neg(M[p]['strat_lo'], M[p]['strat_hi']))
def me_opp(p):
    return (sig_pos(M[p]['match_lo'], M[p]['match_hi']) or sig_pos(M[p]['strat_lo'], M[p]['strat_hi']))
iii = any(me_ok(p) for p in M) and not any(me_opp(p) for p in M)
el = coh[coh.eligible == True]
iv = not (el.diff_lo > 0).any()
vanished = all(not sig_neg(M[p]['beta_lo'], M[p]['beta_hi']) for p in M) or all(M[p]['beta_adj'] > -0.05 for p in M)
verdict = 'ROBUST' if (i_ and ii and iii and iv) else ('VANISHED' if vanished else 'PARTIAL')
dec = dict(criteria={'i_both_CI_below_0': bool(i_), 'ii_both_beta_le_-0.05': bool(ii),
                     'iii_match_or_strat_consistent': bool(iii), 'iv_no_cohort_opposite': bool(iv)},
           vanished_condition=bool(vanished), verdict=verdict,
           consequence={'ROBUST': 'recommend Z2-Z4 pending user approval',
                        'PARTIAL': 'NO-GO for methodology paper headline claim',
                        'VANISHED': 'NO-GO for CARE-PD methodology paper'}[verdict],
           plan_sha256=h, B=B, seed=SEED)
json.dump(dec, open(OUT + '/decision.json', 'w'), indent=2)
print(json.dumps(dec, indent=2))
