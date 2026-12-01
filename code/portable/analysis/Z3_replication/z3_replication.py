"""Z3: protocol-faithful re-implementation of MoCha 2026 #1 (Shen) post-processing under CARE-PD validated_v2 protocols.
Plan: Z3_replication_plan.md (frozen; hash checked). No training, no tuning: uses validated_v2 OOF posteriors
(magf_focal = inductive head, magf_focal_tc = same head + transductive centering c=0.9) and the OFFICIAL post-processing
functions from github.com/jlshen025/codabench mocha/code/run.py (commit a3c7ad5...)."""
import os, sys, json, hashlib, importlib.util, numpy as np, pandas as pd
R = os.environ.get('Z3_ROOT', __import__('os').environ['CAREPD_ROOT']+'')
OUT = R + '/results/Z3_replication'; O = R + '/results/validated_v2/oof'
SHEN = os.environ.get('SHEN_CODE', '/content/shen_codabench/mocha/code')
B = int(os.environ.get('Z3_B', 1000)); SEED = 20261014; SEEDS = range(5)
h = hashlib.sha256(open(OUT + '/Z3_replication_plan.md', 'rb').read()).hexdigest()
assert h in open(OUT + '/PLAN_FREEZE.txt').read(), 'plan changed after freeze'
sys.path.insert(0, R + '/src/v2'); os.environ['V2_ROOT'] = R
from common_v2 import load_labeled_v2, subject_folds, loco_folds, LABELED
fid = {}

# ---------- official functions (F3) ----------
def _logit_adjust_verbatim(P, tau):
    P = np.asarray(P, np.float64); N, K = P.shape
    z0 = P.argmax(1)
    if tau <= 0: return z0
    q = np.clip(P.mean(0), 1e-6, None) ** tau
    Q = P / q[None, :]
    z = (Q / Q.sum(1, keepdims=True)).argmax(1)
    nk = np.bincount(z, minlength=K)
    if (nk > 0).sum() < 2 or nk.max() > 0.85 * N: return z0
    return z
def _pool_verbatim(A, subj, Z, nbr_smooth, nbr_k, post_shrink):
    out = A
    if nbr_smooth > 0:
        us = np.unique(subj)
        if len(us) >= 3:
            Ps = np.stack([A[subj == u][0] for u in us]); Zs = np.stack([Z[subj == u].mean(0) for u in us])
            Zn = Zs / (np.linalg.norm(Zs, axis=1, keepdims=True) + 1e-9); S = Zn @ Zn.T
            k = int(min(max(1, nbr_k), len(us))); idx = np.argsort(-S, axis=1)[:, :k]
            Ps2 = (1 - nbr_smooth) * Ps + nbr_smooth * Ps[idx].mean(1); out = out.copy()
            for u, p in zip(us, Ps2): out[subj == u] = p
    if post_shrink > 0: out = (1 - post_shrink) * out + post_shrink * out.mean(0, keepdims=True)
    return out
try:
    sys.path.insert(0, SHEN)
    spec = importlib.util.spec_from_file_location('shen_run', SHEN + '/run.py'); shen = importlib.util.module_from_spec(spec); spec.loader.exec_module(shen)
    LA, POOL, MINADJ = shen._logit_adjust_decide, shen._pool_beyond_subject, shen._MIN_FOR_ADJUST
    cfg = json.load(open(SHEN + '/config.json')); fid['F3_source'] = 'imported official run.py'
except Exception as e:
    LA, POOL, MINADJ = _logit_adjust_verbatim, _pool_verbatim, 8
    cfg = json.load(open(SHEN + '/config.json')); fid['F3_source'] = f'verbatim copy (import failed: {e})'
rng0 = np.random.default_rng(0); ok = True
for _ in range(200):
    n = int(rng0.integers(8, 60)); P = rng0.dirichlet(np.ones(4), n); s = rng0.integers(0, 6, n).astype(str); Zr = rng0.normal(size=(n, 8))
    ok &= np.array_equal(LA(P, 0.5), _logit_adjust_verbatim(P, 0.5)) and np.allclose(POOL(P, s, Zr, 0.4, 5, 0.0), _pool_verbatim(P, s, Zr, 0.4, 5, 0.0))
fid['F3_functions_identical_on_200_random_inputs'] = bool(ok)
TAU, LAMC, NBR, K = float(cfg['tau']), float(cfg['center_lam']), float(cfg['nbr_smooth']), int(cfg['nbr_k'])
assert (TAU, LAMC, NBR, K, cfg['subj_smooth']) == (0.5, 0.9, 0.4, 5, 1.0)
fid['config'] = cfg; fid['MIN_FOR_ADJUST'] = MINADJ

# ---------- data (F1) ----------
df = load_labeled_v2(); y = df.y.values; uid = df.uid.values; coh = df.cohort.values
ix = pd.read_csv(O + '/index_v2.csv'); fid['F1_index_alignment'] = bool((ix.walk.values == df.walk.values).all() and (ix.y.values == y).all())
zf = np.load(R + '/data/magf_jm.npz', allow_pickle=True)
key = pd.Series(np.arange(len(zf['walk'])), index=[f'{s}/{w}' for s, w in zip(zf['subject'], zf['walk'])])
idx = key.reindex([f'{c}/{s}/{w}' for c, s, w in zip(df.cohort, df.subject, df.walk)]).values.astype(int)
X = zf['X'][idx].astype(np.float32); fid['F1_feature_label_alignment'] = bool((zf['y'][idx] == y).all())

def zfit(Xfit, Xs):
    mu, sd = Xfit.mean(0), Xfit.std(0) + 1e-6; return ((Xs - mu) / sd).astype(np.float32)
def subjmean(P, s):
    A = P.copy()
    for u in np.unique(s): m = s == u; A[m] = P[m].mean(0, keepdims=True)
    return A
def decide(P):
    return LA(P, TAU) if (len(P) >= MINADJ and TAU > 0) else P.argmax(1)
METHODS = ['M1_walk_ind', 'M2_subj_ind', 'M3_walk_tc', 'M4_walk_tc_qdiv', 'M5_subj_tc', 'M6_subj_tc_qdiv', 'M7_shen_full']
INDUCTIVE = {'M1_walk_ind': True, 'M2_subj_ind': True}

preds = {}; f2 = []
for proto in ['SUBJ5', 'LOCO']:
    for s in SEEDS:
        Pi = np.load(f'{O}/{proto}_magf_focal_s{s}.npz')['P']; Pt = np.load(f'{O}/{proto}_magf_focal_tc_s{s}.npz')['P']
        folds = subject_folds(df, 5, s) if proto == 'SUBJ5' else loco_folds(df)
        Y = {m: np.full(len(df), -1) for m in METHODS}
        for tr, te in folds:
            su = uid[te]; pi, pt = Pi[te], Pt[te]
            d = np.log(np.clip(pi, 1e-300, None)) - np.log(np.clip(pt, 1e-300, None)); e = d - d.mean(1, keepdims=True)
            f2.append(float(np.abs(e - e.mean(0, keepdims=True)).max()))
            Zc = zfit(X[tr], X[te]); Zc = Zc - LAMC * Zc.mean(0, keepdims=True)
            Y['M1_walk_ind'][te] = pi.argmax(1)
            Y['M2_subj_ind'][te] = subjmean(pi, su).argmax(1)
            Y['M3_walk_tc'][te] = pt.argmax(1)
            Y['M4_walk_tc_qdiv'][te] = decide(pt)
            A = subjmean(pt, su)
            Y['M5_subj_tc'][te] = A.argmax(1)
            Y['M6_subj_tc_qdiv'][te] = decide(A)
            Y['M7_shen_full'][te] = decide(POOL(A, su, Zc, NBR, K, 0.0))
        assert all((v >= 0).all() for v in Y.values())
        preds[(proto, s)] = Y
fid['F2_max_centering_inconsistency'] = max(f2); fid['F2_pass'] = bool(max(f2) < 1e-3)
fid['F1_pass'] = fid['F1_index_alignment'] and fid['F1_feature_label_alignment']
np.savez_compressed(OUT + '/predicted_labels_PRIVATE.npz', **{f'{p}_s{s}_{m}': v for (p, s), Y in preds.items() for m, v in Y.items()})

# ---------- metrics ----------
def conf(yt, yp): return np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4)
def mf1(C, present=True):
    tp = np.diag(C); sup = C.sum(1); pr = C.sum(0); f = np.where(sup + pr > 0, 2 * tp / np.maximum(sup + pr, 1), 0.0)
    return f[sup > 0].mean() if present else f.mean()
def qwk(yt, yp):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(yt, yp, weights='quadratic') if len(set(yp)) > 1 else 0.0
rows = []
for (p, s), Y in preds.items():
    for m, yp in Y.items():
        C = conf(y, yp)
        rows.append(dict(protocol=p, seed=s, method=m, inductive=INDUCTIVE.get(m, False), mF1_present=mf1(C), mF1_03=mf1(C, False),
                         acc=float((yp == y).mean()), qwk=qwk(y, yp)))
        if p == 'LOCO':
            for c in LABELED:
                mk = coh == c; Cc = conf(y[mk], yp[mk])
                rows.append(dict(protocol='LOCO_cohort_' + c, seed=s, method=m, inductive=INDUCTIVE.get(m, False), mF1_present=mf1(Cc),
                                 mF1_03=mf1(Cc, False), acc=float((yp[mk] == y[mk]).mean()), qwk=np.nan))
per_seed = pd.DataFrame(rows); per_seed.to_csv(OUT + '/per_seed_metrics.csv', index=False)
summary = per_seed.groupby(['protocol', 'method']).agg(mF1_present=('mF1_present', 'mean'), mF1_present_sd=('mF1_present', 'std'),
                                                       mF1_03=('mF1_03', 'mean'), acc=('acc', 'mean'), qwk=('qwk', 'mean')).reset_index()
summary.to_csv(OUT + '/summary_metrics.csv', index=False)

# ---------- paired participant-cluster bootstrap (cohort-stratified; seeds averaged within replicate) ----------
CONTR = {'C1_M2-M1': ('M2_subj_ind', 'M1_walk_ind'), 'C2_M7-M3': ('M7_shen_full', 'M3_walk_tc'), 'C3_M7-M4': ('M7_shen_full', 'M4_walk_tc_qdiv'),
         'C4_M5-M3': ('M5_subj_tc', 'M3_walk_tc'), 'C5_M7-M6': ('M7_shen_full', 'M6_subj_tc_qdiv'), 'C6_M6-M5': ('M6_subj_tc_qdiv', 'M5_subj_tc')}
U = np.unique(uid); ucoh = pd.Series(coh, index=uid).groupby(level=0).first().reindex(U).values
walks_of = {u: np.where(uid == u)[0] for u in U}
brows = []
for p in ['SUBJ5', 'LOCO']:
    rng = np.random.default_rng(SEED)
    obs = {c: {k: np.mean([(mf1(conf(y, preds[(p, s)][a])) - mf1(conf(y, preds[(p, s)][b]))) if k == 'mF1_present' else
                           ((preds[(p, s)][a] == y).mean() - (preds[(p, s)][b] == y).mean()) for s in SEEDS]) for k in ['mF1_present', 'acc']}
           for c, (a, b) in CONTR.items()}
    bs = {c: {'mF1_present': [], 'acc': []} for c in CONTR}
    groups = [U[ucoh == c] for c in LABELED]
    for _ in range(B):
        us = np.concatenate([rng.choice(g, len(g)) for g in groups]); wi = np.concatenate([walks_of[u] for u in us]); yt = y[wi]
        for c, (a, b) in CONTR.items():
            dm = []; da = []
            for s in SEEDS:
                pa, pb = preds[(p, s)][a][wi], preds[(p, s)][b][wi]
                dm.append(mf1(conf(yt, pa)) - mf1(conf(yt, pb))); da.append((pa == yt).mean() - (pb == yt).mean())
            bs[c]['mF1_present'].append(np.mean(dm)); bs[c]['acc'].append(np.mean(da))
    for c in CONTR:
        for k in ['mF1_present', 'acc']:
            lo, hi = np.percentile(bs[c][k], [2.5, 97.5])
            brows.append(dict(protocol=p, contrast=c, metric=k, diff=obs[c][k], lo=lo, hi=hi))
contr = pd.DataFrame(brows); contr.to_csv(OUT + '/contrasts_bootstrap.csv', index=False)

# ---------- within-participant label variation ----------
nw = pd.Series(1, index=uid).groupby(level=0).sum().reindex(U).values
mixed = pd.Series(y, index=uid).groupby(level=0).nunique().reindex(U).values > 1
def part_stats(yp):
    out = {}
    for j, u in enumerate(U):
        w = walks_of[u]; yt, pp = y[w], yp[w]; n = len(w)
        cy = np.bincount(yt, minlength=4) / n; cp = np.bincount(pp, minlength=4) / n
        out[u] = ((pp == yt).mean(), (pp == yt).mean() - (cy * cp).sum(), len(np.unique(pp)) > 1)
    return out
wrows = []; pdat = {}
for p in ['SUBJ5', 'LOCO']:
    for m in METHODS:
        st = [part_stats(preds[(p, s)][m]) for s in SEEDS]
        acc = np.array([[st[k][u][0] for u in U] for k in range(5)]).mean(0)
        A = np.array([[st[k][u][1] for u in U] for k in range(5)]).mean(0)
        multi = np.array([[st[k][u][2] for u in U] for k in range(5)]).mean(0)
        pdat[(p, m)] = dict(acc=acc, A=A)
        for grp, mk in [('mixed', mixed & (nw >= 2)), ('homogeneous', (~mixed) & (nw >= 2))]:
            wrows.append(dict(protocol=p, method=m, group=grp, n_participants=int(mk.sum()), acc_participant_mean=acc[mk].mean(),
                              alignment_A_mean=A[mk].mean(), share_with_multiple_predicted_labels=multi[mk].mean()))
wp = pd.DataFrame(wrows)
# bootstrap CIs: A for mixed per method; accuracy diff M7-M4 per group
crow = []
for p in ['SUBJ5', 'LOCO']:
    rng = np.random.default_rng(SEED + 1)
    for grp, mk in [('mixed', mixed & (nw >= 2)), ('homogeneous', (~mixed) & (nw >= 2))]:
        ids = np.where(mk)[0]; gcoh = ucoh[ids]
        def boot(v):
            vals = []
            for _ in range(B):
                sel = np.concatenate([rng.choice(ids[gcoh == c], (gcoh == c).sum()) for c in np.unique(gcoh)]); vals.append(v[sel].mean())
            return np.percentile(vals, [2.5, 97.5])
        d = pdat[(p, 'M7_shen_full')]['acc'] - pdat[(p, 'M4_walk_tc_qdiv')]['acc']; lo, hi = boot(d)
        crow.append(dict(protocol=p, group=grp, quantity='acc M7-M4 (participant-equal)', est=d[ids].mean(), lo=lo, hi=hi))
        d = pdat[(p, 'M2_subj_ind')]['acc'] - pdat[(p, 'M1_walk_ind')]['acc']; lo, hi = boot(d)
        crow.append(dict(protocol=p, group=grp, quantity='acc M2-M1 (participant-equal)', est=d[ids].mean(), lo=lo, hi=hi))
        if grp == 'mixed':
            for m in ['M1_walk_ind', 'M4_walk_tc_qdiv', 'M7_shen_full']:
                v = pdat[(p, m)]['A']; lo, hi = boot(v)
                crow.append(dict(protocol=p, group=grp, quantity=f'alignment A {m}', est=v[ids].mean(), lo=lo, hi=hi))
wp.to_csv(OUT + '/within_participant_summary.csv', index=False)
pd.DataFrame(crow).to_csv(OUT + '/within_participant_bootstrap.csv', index=False)
json.dump(fid, open(OUT + '/fidelity_checks.json', 'w'), indent=2, default=str)

# ---------- decision (frozen rule) ----------
cr = pd.DataFrame(crow); ct = contr[(contr.metric == 'mF1_present') & (contr.contrast == 'C3_M7-M4')].set_index('protocol')
a = fid['F1_pass'] and fid['F2_pass'] and fid['F3_functions_identical_on_200_random_inputs']
b = ct.loc['SUBJ5', 'hi'] < 0
c = not (ct.loc['LOCO', 'lo'] > 0)
dd = cr[(cr.group == 'mixed') & (cr.quantity == 'acc M7-M4 (participant-equal)')].set_index('protocol')
d = bool((dd.hi < 0).all())
dec = dict(criteria=dict(a_fidelity=bool(a), b_SUBJ5_M7_below_M4=bool(b), c_LOCO_not_above=bool(c), d_mixed_loss_both=d),
           verdict='GO' if (a and b and c and d) else 'NO-GO', plan_sha256=h, B=B, seed=SEED, fidelity=fid)
json.dump(dec, open(OUT + '/decision.json', 'w'), indent=2, default=str)
print(json.dumps({k: v for k, v in dec.items() if k != 'fidelity'}, indent=1)); print(json.dumps(fid, indent=1, default=str))
