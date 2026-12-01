"""Z2: modal-label ceiling vs beyond-ceiling loss (plan: Z2_analysis_plan.md, frozen).
Read-only use of results/validated_v2/oof. No training. Outputs to results/Z2_ceiling_analysis/."""
import os, json, hashlib
import numpy as np, pandas as pd

R = os.environ.get('Z2_ROOT', __import__('os').environ['CAREPD_ROOT']+'')
O = R + '/results/validated_v2/oof'
OUT = R + '/results/Z2_ceiling_analysis'
B = int(os.environ.get('Z2_B', 2000))
NFLIP = int(os.environ.get('Z2_NFLIP', 5000))
NREP = int(os.environ.get('Z2_NREP', 20))
SEED = 20261014
PRIMARY = {'SUBJ5': {'speed_LR': range(5), 'bio_LR': range(3), 'bio_HGB': range(5), 'magf_focal': range(5)},
           'LOCO': {'speed_LR': [0], 'bio_LR': [0], 'bio_HGB': [0], 'magf_focal': range(5)}}
DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]
ELIG = ['3DGait', 'BMCLab', 'T-SDU-PD']

plan = OUT + '/Z2_analysis_plan.md'
h = hashlib.sha256(open(plan, 'rb').read()).hexdigest()
assert h in open(OUT + '/PLAN_FREEZE.txt').read(), 'plan changed after freeze'

ix = pd.read_csv(O + '/index_v2.csv')
Y = ix.y.values
uids, inv = np.unique(ix.uid.values, return_inverse=True)
NU, K = len(uids), 4
cohort = ix.groupby('uid').cohort.first().reindex(uids).values
nwalk = np.bincount(inv, minlength=NU)

def onehot_counts(lbl):
    C = np.zeros((NU, K)); np.add.at(C, (inv, lbl), 1); return C

def terms(P, y):
    """Per-participant a_w, a_s, a_w0, M for labels y (array over walks)."""
    pw = P.argmax(1)
    S = np.zeros((NU, P.shape[1])); np.add.at(S, inv, P)
    ps = S.argmax(1)
    n = nwalk.astype(float)
    a_w = np.bincount(inv, weights=(pw == y).astype(float), minlength=NU) / n
    a_s = np.bincount(inv, weights=(ps[inv] == y).astype(float), minlength=NU) / n
    Cy = onehot_counts(y); Cp = onehot_counts(pw)
    a_w0 = (Cp / n[:, None] * Cy / n[:, None]).sum(1)
    M = Cy.max(1) / n
    return a_w, a_s, a_w0, M

def load(proto, m, s):
    P = np.load(f'{O}/{proto}_{m}_s{s}.npz')['P']; assert P.shape[0] == len(Y); return P

def avg_terms(proto, y, models=None):
    """Average over seeds within model, then over models. Returns dict of arrays (per participant)."""
    models = models or PRIMARY[proto]
    acc = []
    for m, seeds in models.items():
        t = np.mean([np.array(terms(load(proto, m, s), y)) for s in seeds], 0)
        acc.append(t)
    a_w, a_s, a_w0, M = np.mean(acc, 0)
    return dict(a_w=a_w, a_s=a_s, a_w0=a_w0, M=M)

def frame(t):
    d = pd.DataFrame(t, index=uids)
    d['cohort'] = cohort; d['n'] = nwalk
    d['L'] = d.a_w - d.a_s; d['A'] = d.a_w - d.a_w0; d['L0'] = d.a_w0 - d.a_s
    d['U'] = np.maximum(0, d.a_w - d.M); d['S'] = d.M - d.a_s; d['C0'] = d.a_w0 - d.M
    d['mf'] = 1 - d.M
    return d

mixed = (pd.Series(Y).groupby(inv).nunique().values > 1)

def boot(d, fn, rng, B=B):
    G = [g.index.values for _, g in d.groupby('cohort')]
    v = []
    for _ in range(B):
        bd = d.loc[np.concatenate([rng.choice(g, len(g)) for g in G])]
        try: v.append(fn(bd))
        except Exception: v.append(np.nan)
    v = np.array(v, float)
    return np.nanpercentile(v, [2.5, 97.5])

def ratio(num, den):
    def f(x):
        dn = x[den].mean()
        return x[num].mean() / dn if dn > 0 else np.nan
    return f

def signflip_p(d, col, rng, n=NFLIP):
    """One-sided H1: mean>0. Sign flips of participant-level values (null: symmetric around 0)."""
    x = d[col].values; obs = x.mean(); cnt = 0
    for _ in range(n):
        cnt += (x * rng.choice([-1, 1], len(x))).mean() >= obs
    return (cnt + 1) / (n + 1)

def summarize(d, label, proto, rng):
    row = dict(protocol=proto, sample=label, n_participants=len(d),
               cohorts=';'.join(sorted(d.cohort.unique())))
    for c in ['a_w', 'a_s', 'a_w0', 'M', 'L', 'A', 'L0', 'U', 'S', 'C0']:
        lo, hi = boot(d, lambda x, c=c: x[c].mean(), rng)
        row[c] = d[c].mean(); row[c + '_lo'] = lo; row[c + '_hi'] = hi
    for nm, num in [('MS', 'L0'), ('CS', 'U'), ('AS', 'A')]:
        f = ratio(num, 'L'); lo, hi = boot(d, f, rng)
        row[nm] = f(d); row[nm + '_lo'] = lo; row[nm + '_hi'] = hi
    row['A_signflip_p'] = signflip_p(d, 'A', rng)
    return row

rows, coh_rows, model_rows, syn_rows, homog_rows = [], [], [], [], []
for proto in ['SUBJ5', 'LOCO']:
    rng = np.random.default_rng(SEED)
    d = frame(avg_terms(proto, Y))
    d['mixed'] = mixed.astype(int)
    d.to_csv(f'{OUT}/observed_participant_terms_{proto}.csv')
    dm = d[(d.n >= 2) & (d.mixed == 1)]
    rows.append(summarize(dm, 'primary: all mixed', proto, rng))
    rows.append(summarize(dm[dm.cohort != '3DGait'], 'sens: excl 3DGait', proto, rng))
    rows.append(summarize(dm[dm.cohort.isin(ELIG)], 'sens: Z1-eligible cohorts', proto, rng))
    for c, g in dm.groupby('cohort'):
        r = summarize(g, 'cohort', proto, rng); r['cohort'] = c; coh_rows.append(r)
    dh = d[(d.n >= 2) & (d.mixed == 0)]
    for c, g in dh.groupby('cohort'):
        homog_rows.append(dict(protocol=proto, cohort=c, n=len(g), a_w=g.a_w.mean(), a_s=g.a_s.mean(),
                               L=g.L.mean(), A=g.A.mean(), M=g.M.mean()))
    for m, seeds in PRIMARY[proto].items():
        dd = frame(avg_terms(proto, Y, {m: seeds})); dd['mixed'] = mixed.astype(int)
        dd = dd[(dd.n >= 2) & (dd.mixed == 1)]
        r = summarize(dd, 'per-model', proto, rng); r['model'] = m; model_rows.append(r)
    # ---------- SYNTHETIC (semi-synthetic homogenization) ----------
    modal = np.array([np.bincount(Y[inv == u], minlength=K).argmax() for u in range(NU)])
    idx_mixed_nonmodal = np.where(mixed[inv] & (Y != modal[inv]))[0]
    keep_ids = set(dm.index)
    for t in DOSES:
        reps = []
        for r_ in range(NREP):
            rs = np.random.default_rng(SEED + 1000 * int(t * 100) + r_)
            y2 = Y.copy()
            if t < 1.0:
                flip = idx_mixed_nonmodal[rs.random(len(idx_mixed_nonmodal)) >= t]
                y2[flip] = modal[inv[flip]]
            dd = frame(avg_terms(proto, y2))
            reps.append(dd.loc[list(keep_ids), ['a_w', 'a_s', 'a_w0', 'M', 'L', 'A', 'L0', 'U', 'mf']])
            if t == 1.0: break  # deterministic
        ds = sum(reps) / len(reps)
        ds['cohort'] = dm.cohort
        for samp, sub in [('primary: all mixed', ds), ('sens: excl 3DGait', ds[ds.cohort != '3DGait'])]:
            row = dict(protocol=proto, dose_t=t, sample=samp, n=len(sub), data_type='SYNTHETIC' if t < 1 else 'observed (t=1)')
            for c in ['mf', 'M', 'L', 'A', 'L0', 'U']:
                lo, hi = boot(sub, lambda x, c=c: x[c].mean(), rng, B=500)
                row[c] = sub[c].mean(); row[c + '_lo'] = lo; row[c + '_hi'] = hi
            syn_rows.append(row)

res = pd.DataFrame(rows); res.to_csv(OUT + '/observed_decomposition.csv', index=False)
pd.DataFrame(coh_rows).to_csv(OUT + '/observed_by_cohort.csv', index=False)
pd.DataFrame(model_rows).to_csv(OUT + '/observed_by_model.csv', index=False)
pd.DataFrame(homog_rows).to_csv(OUT + '/observed_homogeneous_reference.csv', index=False)
pd.DataFrame(syn_rows).to_csv(OUT + '/synthetic_homogenization_dose.csv', index=False)

# ---------- decision rule (frozen) ----------
P = {r['protocol']: r for r in rows if r['sample'] == 'primary: all mixed'}
X = {r['protocol']: r for r in rows if r['sample'] == 'sens: excl 3DGait'}
a = all(P[p]['A_lo'] > 0 and P[p]['A'] >= 0.03 for p in P)
b = all(not np.isnan(P[p]['MS']) and P[p]['MS'] < 0.5 for p in P)
c = X['SUBJ5']['A_lo'] > 0
math_ = all((np.isnan(P[p]['MS']) or P[p]['MS'] >= 0.5) for p in P) or all(P[p]['A_lo'] <= 0 for p in P)
verdict = 'BEYOND' if (a and b and c) else ('LARGELY MATHEMATICAL' if math_ else 'MIXED')
dec = dict(criteria=dict(a_A_positive_both=bool(a), b_MS_below_half_both=bool(b), c_A_positive_SUBJ5_excl3DGait=bool(c)),
           largely_mathematical_condition=bool(math_), verdict=verdict,
           consequence={'BEYOND': 'originality plausible; Z3/Z4 only with user approval',
                        'MIXED': 'NO-GO for Q1 main project',
                        'LARGELY MATHEMATICAL': 'NO-GO for Q1 main project'}[verdict],
           plan_sha256=h, B=B, seed=SEED)
json.dump(dec, open(OUT + '/decision.json', 'w'), indent=2)
print(json.dumps(dec, indent=2))
