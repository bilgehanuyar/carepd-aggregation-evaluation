"""Paired participant-level cluster bootstrap of aggregation effects on the SAME out-of-fold posteriors.
Delta = metric(aggregation) - metric(walk). B=500. Seeds pooled by reporting each seed separately + mean."""
import sys, os, glob, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import *
from sklearn.metrics import f1_score
def mf1(y,yh): return f1_score(y,yh,labels=[0,1,2,3],average='macro',zero_division=0)
df=load_labeled(); y=df.y.values; groups=df.uid.values; ug=np.unique(groups); idx={g:np.where(groups==g)[0] for g in ug}
rows=[]
models = sys.argv[1].split(',') if len(sys.argv)>1 else ['speed_LR','bio_LR','bio_HGB','bio+meta_LR','magf_focal','magf_focal_tc']
for f in sorted(glob.glob(f'{ROOT}/results/oof/*.npz')):
    name=os.path.basename(f)[:-4]; proto, rest = name.split('_',1); model, seed = rest.rsplit('_s',1)
    if model not in models: continue
    P=np.load(f)['P']
    if len(P)!=len(df): continue
    yh={'walk':P.argmax(1),'session':aggregate(P,df.sid).argmax(1),'subject':aggregate(P,df.uid).argmax(1)}
    rng=np.random.default_rng(int(seed)); D={'session':[], 'subject':[]}
    for b in range(500):
        ii=np.concatenate([idx[g] for g in rng.choice(ug,len(ug),replace=True)])
        base=mf1(y[ii],yh['walk'][ii])
        for a in D: D[a].append(mf1(y[ii],yh[a][ii])-base)
    for a in D:
        d=np.array(D[a]); rows.append(dict(protocol=proto, model=model, seed=int(seed), comparison=f'{a}-walk', delta_mF1_03=mf1(y,yh[a])-mf1(y,yh['walk']), ci_lo=np.percentile(d,2.5), ci_hi=np.percentile(d,97.5), p_le0=float((d<=0).mean()), p_ge0=float((d>=0).mean())))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f'{ROOT}/results/paired_aggregation_stats.csv', index=False)
