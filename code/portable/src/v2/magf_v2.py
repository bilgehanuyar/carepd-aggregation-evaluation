"""validated_v2 MotionAGFormer-S probe. FIX vs v1 magf_probe.py: in v1 the z-score statistics were fit on the WHOLE
outer-training fold, including the 15% inner validation participants used for epoch selection (inner-validation
normalisation leak). Here: epoch selection uses a scaler fit on the inner-train part only; the final head is refit on the
full outer-train fold with a scaler fit on that fold. Also: selection metric = mF1_present on the inner split; seeds 0-4.
Features: data/magf_jm.npz (frozen MAGF-S, official checkpoint md5 2c0d06b6..., joint-mean 512-d, float16).
'tc' variant = transductive test-mean centering (c=0.9) of the target fold - label-free but NOT inductive."""
import sys, os, time, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch, torch.nn as nn
from common_v2 import *
from sklearn.model_selection import GroupShuffleSplit
torch.set_num_threads(1); CSV=f'{OUT}/experiment_results_v2_magf.csv'
def focal(lg, t, g=1.0):
    ce=nn.functional.cross_entropy(lg,t,reduction='none'); return ((1-torch.exp(-ce))**g*ce).mean()
def fit(X, y, ep, seed, Xva=None, yva=None):
    torch.manual_seed(seed); m=nn.Linear(X.shape[1],4); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-3)
    sch=torch.optim.lr_scheduler.StepLR(opt,1,0.99); xt=torch.tensor(X); yt=torch.tensor(y); best=(-1,ep)
    for e in range(1,ep+1):
        perm=torch.randperm(len(xt))
        for i in range(0,len(xt),64):
            ix=perm[i:i+64]; opt.zero_grad(); focal(m(xt[ix]),yt[ix]).backward(); opt.step()
        sch.step()
        if Xva is not None:
            with torch.no_grad(): s=metrics(yva, torch.softmax(m(torch.tensor(Xva)),1).numpy())['mF1_present']
            if s>best[0]: best=(s,e)
    return m, best[1]
def z(Xfit, *Xs):
    mu,sd=Xfit.mean(0),Xfit.std(0)+1e-6; return [((x-mu)/sd).astype(np.float32) for x in Xs]
def head_fold(X, y, groups, tr, te, seed, center):
    a,b=next(GroupShuffleSplit(1,test_size=0.15,random_state=seed).split(tr, groups=groups[tr]))
    Za,Zb=z(X[tr][a], X[tr][a], X[tr][b])                      # inner scaler: inner-train only (v1 leak fixed)
    _,ep=fit(Za, y[tr][a], 80, seed, Zb, y[tr][b])
    Ztr,Zte=z(X[tr], X[tr], X[te])
    m,_=fit(Ztr, y[tr], ep, seed)
    if center: Zte=Zte-center*Zte.mean(0)
    with torch.no_grad(): return torch.softmax(m(torch.tensor(Zte)),1).numpy(), ep
if __name__=='__main__':
    df=load_labeled_v2(); zf=np.load(os.environ.get('V2_MAGF', f'{ROOT}/data/magf_jm.npz'), allow_pickle=True)
    key=pd.Series(np.arange(len(zf['walk'])), index=[f'{s}/{w}' for s,w in zip(zf['subject'],zf['walk'])])
    idx=key.reindex([f'{c}/{s}/{w}' for c,s,w in zip(df.cohort,df.subject,df.walk)]).values
    assert not pd.isna(idx).any(); idx=idx.astype(int); X=zf['X'][idx].astype(np.float32); y=df.y.values
    assert (zf['y'][idx]==y).all(); print('aligned', len(df), flush=True)
    seeds=[int(x) for x in env_list('V2_SEEDS',['0','1','2','3','4'])]
    for proto in env_list('V2_PROTOCOLS',['SUBJ5','LOCO']):
        for seed in seeds:
            folds=subject_folds(df,5,seed) if proto=='SUBJ5' else loco_folds(df)
            for variant, center in [('magf_focal',None),('magf_focal_tc',0.9)]:
                t0=time.time(); P=np.zeros((len(df),4)); eps=[]
                for tr,te in folds: p,ep=head_fold(X,y,df.uid.values,tr,te,seed,center); P[te]=p; eps.append(ep)
                np.savez_compressed(f'{OUT}/oof/{proto}_{variant}_s{seed}.npz', P=P)
                r=dict(stage='v2_baseline', protocol=proto, seed=seed, model=variant, aggregation='walk', inductive=center is None, n_walks=len(df), n_features=512, inner_C=f'epochs={eps}', sec=round(time.time()-t0,1))
                r.update(metrics(y,P)); log_result(r, CSV)
                print(proto, seed, variant, 'mF1_03=%.3f mF1_present=%.3f'%(r['mF1_03'],r['mF1_present']), eps, f"{r['sec']}s", flush=True)
    print('ALLDONE', flush=True)
