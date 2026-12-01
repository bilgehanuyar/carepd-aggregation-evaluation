"""Official-benchmark-style learned baseline: frozen MotionAGFormer-S (H36M) features (side view, joint-mean 512-d,
extracted with Shen 2026's public code) + linear head with the CARE-PD/MoCha#1 recipe (z-score, Linear(512,4), focal loss
a=1 g=1, AdamW lr1e-3 wd1e-3 bs64, StepLR .99). DIFFERENCE vs Shen: epoch tuning uses a PARTICIPANT-GROUPED 15% split
(Shen used a random walk-level split, which mixes walks of the same participant). Inductive by default;
'tc' variant = transductive test-mean centering c=0.9 (label-free, flagged inductive=False)."""
import sys, os, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch, torch.nn as nn, time
from common import *
from sklearn.model_selection import GroupShuffleSplit
torch.set_num_threads(2)
def focal(logits, t, g=1.0):
    ce = nn.functional.cross_entropy(logits, t, reduction='none'); pt = torch.exp(-ce); return ((1-pt)**g*ce).mean()
def fit(X, y, ep, seed, Xva=None, yva=None):
    torch.manual_seed(seed); m = nn.Linear(X.shape[1], 4); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, 1, 0.99); xt=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y)
    best=(-1, ep, None)
    for e in range(1, ep+1):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 64):
            idx=perm[i:i+64]; opt.zero_grad(); focal(m(xt[idx]), yt[idx]).backward(); opt.step()
        sch.step()
        if Xva is not None:
            with torch.no_grad(): f = metrics(yva, torch.softmax(m(torch.tensor(Xva,dtype=torch.float32)),1).numpy())['mF1_03']
            if f > best[0]: best=(f, e, {k:v.clone() for k,v in m.state_dict().items()})
    return m, best[1]
def head_fold(X, y, groups, tr, te, seed, center=None):
    mu, sd = X[tr].mean(0), X[tr].std(0)+1e-6; Z = (X-mu)/sd
    gss = GroupShuffleSplit(1, test_size=0.15, random_state=seed); a,b = next(gss.split(tr, groups=groups[tr]))
    _, ep = fit(Z[tr][a], y[tr][a], 80, seed, Z[tr][b], y[tr][b])
    m, _ = fit(Z[tr], y[tr], ep, seed)
    Zte = Z[te] - (center*Z[te].mean(0) if center else 0)
    with torch.no_grad(): return torch.softmax(m(torch.tensor(Zte,dtype=torch.float32)),1).numpy(), ep
if __name__=='__main__':
    df = load_labeled(); z = np.load(f'{ROOT}/data/magf_jm.npz', allow_pickle=True)
    key = pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s,w in zip(z['subject'],z['walk'])])  # npz subject already 'cohort/subj'
    idx = key.reindex([f'{c}/{s}/{w}' for c,s,w in zip(df.cohort,df.subject,df.walk)]).values
    print('aligned', np.isfinite(idx.astype(float)).sum(), '/', len(df), flush=True)
    keep = ~pd.isna(idx); df = df[keep].reset_index(drop=True); X = z['X'][idx[keep].astype(int)].astype(np.float32); y = df.y.values
    assert (z['y'][idx[keep].astype(int)]==y).all(), 'label mismatch'
    for proto, seeds in [('SUBJ5',[0,1,2]),('LOCO',[0,1,2])]:
        for seed in seeds:
            folds = subject_folds(df,5,seed) if proto=='SUBJ5' else loco_folds(df)
            for variant, center in [('magf_focal', None), ('magf_focal_tc', 0.9)]:
                P=np.zeros((len(df),4)); eps=[]; t0=time.time()
                for tr,te in folds:
                    p, ep = head_fold(X, y, df.uid.values, tr, te, seed, center); P[te]=p; eps.append(ep)
                np.savez_compressed(f'{ROOT}/results/oof/{proto}_{variant}_s{seed}.npz', P=P, idx=df.index.values)
                for agg in ['walk','session','subject']:
                    Q = P if agg=='walk' else aggregate(P, df.sid if agg=='session' else df.uid)
                    row=dict(stage='D_baseline', protocol=proto, seed=seed, model=variant, aggregation=agg, inductive=center is None, n_walks=len(df), n_subjects=df.uid.nunique(), n_features=512, train_sec=round(time.time()-t0,1), inner_C=f'epochs={eps}')
                    row.update(metrics(y,Q))
                    if proto=='LOCO':
                        for c in LABELED:
                            mk=(df.cohort==c).values; mm=metrics(y[mk],Q[mk]); row[f'{c}_mF1_03']=mm['mF1_03']; row[f'{c}_mF1_02']=mm['mF1_02']; row[f'{c}_bacc']=mm['bacc']
                        row['meanCohort_mF1_02']=float(np.mean([row[f'{c}_mF1_02'] for c in LABELED]))
                    log_result(row)
                print(proto, seed, variant, 'walk=%.3f sess=%.3f subj=%.3f'%(metrics(y,P)['mF1_03'], metrics(y,aggregate(P,df.sid))['mF1_03'], metrics(y,aggregate(P,df.uid))['mF1_03']), 'eps', eps, flush=True)
