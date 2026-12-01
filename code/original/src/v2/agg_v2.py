"""validated_v2 aggregation re-analysis (no training; uses v2 OOF posteriors).
Aggregations of per-walk posteriors (label-free): walk | unit_doc (documented annotation unit) | unit_emp (empirical
day/video units, NOT documented) | subject (MoCha#1 style) | random_ctrl (random partition inside each participant with
the same group-size multiset as unit_doc; 10 draws averaged) -> separates 'grouping per se' from 'the right grouping'.
Outputs: aggregation_v2.csv (all metrics, overall + per cohort), aggregation_paired_v2.csv (participant-cluster bootstrap,
B=500, paired deltas), heterogeneity_v2.csv (subject-aggregation effect split by within-participant label heterogeneity)."""
import sys, os, glob, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common_v2 import *
from sklearn.metrics import f1_score
MODELS=['speed_LR','bio_LR','bio_HGB','magf_focal','magf_focal_tc']
df=load_labeled_v2(); y=df.y.values; uid=df.uid.values
def random_partition_keys(rng):
    keys=np.empty(len(df),object)
    for u,g in df.groupby('uid'):
        sizes=g.groupby('unit_doc').size().values; ix=rng.permutation(g.index.values); s=0
        for k,n in enumerate(sizes): keys[ix[s:s+n]]=f'{u}#{k}'; s+=n
    return keys
def mfp(yt,yp):
    pres=sorted(set(yt.tolist())); return f1_score(yt,yp,labels=pres,average='macro',zero_division=0)
rows=[]; prow=[]; het=[]
ug=np.unique(uid); gidx={g:np.where(uid==g)[0] for g in ug}
mixed=df.groupby('uid').y.transform('nunique').values>1
for f in sorted(glob.glob(f'{OUT}/oof/*.npz')):
    name=os.path.basename(f)[:-4]; proto,rest=name.split('_',1); model,seed=rest.rsplit('_s',1); seed=int(seed)
    if model not in MODELS: continue
    P=np.load(f)['P']; assert len(P)==len(df)
    A={'walk':P,'unit_doc':aggregate(P,df.unit_doc),'unit_emp':aggregate(P,df.unit_emp),'subject':aggregate(P,uid)}
    rng=np.random.default_rng(1000+seed); RC=[aggregate(P,random_partition_keys(rng)) for _ in range(10)]
    for a,Q in list(A.items())+[('random_ctrl',None)]:
        if a=='random_ctrl':
            ms=[metrics(y,q) for q in RC]; m={k:float(np.mean([x[k] for x in ms])) for k in ms[0]}
        else: m=metrics(y,Q)
        r=dict(protocol=proto,model=model,seed=seed,aggregation=a); r.update(m)
        for c in LABELED:
            mk=(df.cohort==c).values
            if a=='random_ctrl': r[f'{c}_mF1_present']=float(np.mean([mfp(y[mk],q[mk].argmax(1)) for q in RC])); r[f'{c}_acc']=float(np.mean([(q[mk].argmax(1)==y[mk]).mean() for q in RC]))
            else: r[f'{c}_mF1_present']=mfp(y[mk],Q[mk].argmax(1)); r[f'{c}_acc']=float((Q[mk].argmax(1)==y[mk]).mean())
        rows.append(r)
    yh={a:Q.argmax(1) for a,Q in A.items()}; yh['random_ctrl']=RC[0].argmax(1)
    b_rng=np.random.default_rng(seed); comps=[('subject','walk'),('unit_doc','walk'),('unit_emp','walk'),('subject','unit_doc'),('unit_doc','random_ctrl')]
    D={c:{'mF1_present':[], 'acc':[]} for c in comps}
    for _ in range(500):
        ii=np.concatenate([gidx[g] for g in b_rng.choice(ug,len(ug),replace=True)])
        for c in comps:
            D[c]['mF1_present'].append(mfp(y[ii],yh[c[0]][ii])-mfp(y[ii],yh[c[1]][ii])); D[c]['acc'].append((yh[c[0]][ii]==y[ii]).mean()-(yh[c[1]][ii]==y[ii]).mean())
    for c in comps:
        for met in ['mF1_present','acc']:
            d=np.array(D[c][met]); full=(mfp(y,yh[c[0]])-mfp(y,yh[c[1]])) if met=='mF1_present' else ((yh[c[0]]==y).mean()-(yh[c[1]]==y).mean())
            prow.append(dict(protocol=proto,model=model,seed=seed,comparison=f'{c[0]}-{c[1]}',metric=met,delta=full,ci_lo=np.percentile(d,2.5),ci_hi=np.percentile(d,97.5)))
    for grp,mk in [('homogeneous_label_participants',~mixed),('mixed_label_participants',mixed)]:
        for c in LABELED+['ALL']:
            m2=mk&((df.cohort==c).values if c!='ALL' else True)
            if m2.sum()==0: continue
            het.append(dict(protocol=proto,model=model,seed=seed,group=grp,cohort=c,n_walks=int(m2.sum()),n_participants=int(df.uid[m2].nunique()),
                acc_walk=float((yh['walk'][m2]==y[m2]).mean()),acc_unit_doc=float((yh['unit_doc'][m2]==y[m2]).mean()),acc_subject=float((yh['subject'][m2]==y[m2]).mean())))
    print(name, 'done', flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/aggregation_v2.csv',index=False); pd.DataFrame(prow).to_csv(f'{OUT}/aggregation_paired_v2.csv',index=False); pd.DataFrame(het).to_csv(f'{OUT}/heterogeneity_v2.csv',index=False)
print('ALLDONE')
