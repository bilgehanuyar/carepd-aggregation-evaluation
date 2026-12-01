"""H4 stage 3: participant-cluster paired bootstrap (B=1000) over results/h4_pilot/agg/*.npz.
S-multi and S-single (random draw per replicate and seed); random-grouping control uses a random partition per
replicate and seed. Deltas averaged over seeds within each replicate (SUBJ5: 5 seeds; LOCO: 1).
Outputs: bootstrap_cells.csv, bootstrap_subgroups.csv, bootstrap_cohorts.csv, absolute_scores.csv,
heterogeneity_auc.csv, decision.json."""
import sys, os, glob, json; sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src/v2')
import numpy as np, pandas as pd
from common_v2 import ROOT, LABELED
from sklearn.metrics import roc_auc_score
OUT=f'{ROOT}/results/h4_pilot'; B=1000
def mf1w(y, yh, w):
    keep=(yh>=0)&(w>0)
    if not keep.any(): return np.nan
    C=np.bincount(y[keep]*4+yh[keep], weights=w[keep], minlength=16).reshape(4,4); tp=np.diag(C); sup=C.sum(1); pred=C.sum(0)
    pres=sup>0; f=np.where(sup+pred>0, 2*tp/np.maximum(sup+pred,1e-12), 0.0); return float(f[pres].mean())
def accw(y, yh, w):
    keep=(yh>=0)&(w>0); return float(np.average(y[keep]==yh[keep], weights=w[keep])) if keep.any() else np.nan
cells=[]; subg=[]; coh=[]; absr=[]; aucs=[]
for proto in ['SUBJ5','LOCO']:
    for model in ['speed_LR','bio_HGB','magf_LR']:
        # materialise npz into dicts (NpzFile re-reads from disk on every access)
        fs=sorted(glob.glob(f'{OUT}/agg/{proto}_{model}_s*.npz'))
        if not fs: continue
        Z=[{k:v for k,v in np.load(f, allow_pickle=True).items()} for f in fs]; y=Z[0]['y']; uid=Z[0]['uid']; mixed=Z[0]['mixed']; cohort=Z[0]['cohort']
        U=np.unique(uid); uix=np.searchsorted(U, uid); rng=np.random.default_rng(12345)
        hu=pd.DataFrame({'uid':uid,'h':Z[0]['h_u'],'mixed':mixed}).drop_duplicates('uid')
        aucs.append(dict(protocol=proto,model=model,auc_h_vs_mixed=roc_auc_score(hu.mixed,hu.h),n_participants=len(hu)))
        def scores(w, sub=None, rsel=None, qsel=None):
            """returns dict agg->(multi metric list over seeds), (single list)"""
            out={}
            for met,fn in [('mF1',mf1w),('acc',accw)]:
                for a in ['A0','A1','A2']:
                    out[(met,'multi',a)]=np.mean([fn(y, z[a], w*(sub if sub is not None else 1)) for z in Z])
                    if rsel is None:
                        out[(met,'single',a)]=np.mean([np.nanmean([fn(y, z['S'+a[1]][r], w*(sub if sub is not None else 1)) for r in range(z['S0'].shape[0])]) for z in Z])
                    else:
                        out[(met,'single',a)]=np.mean([fn(y, z['S'+a[1]][rsel[i]], w*(sub if sub is not None else 1)) for i,z in enumerate(Z)])
                out[(met,'multi','A3')]=np.mean([ (np.mean([fn(y, z['R'][q], w*(sub if sub is not None else 1)) for q in range(z['R'].shape[0])]) if qsel is None else fn(y, z['R'][qsel[i]], w*(sub if sub is not None else 1))) for i,z in enumerate(Z)])
            return out
        groups={'ALL':None,'mixed':mixed.astype(float),'homog':(~mixed).astype(float)}
        groups.update({f'cohort:{c}':(cohort==c).astype(float) for c in LABELED})
        point={g:scores(np.ones(len(y)), sub) for g,sub in groups.items()}
        for (met,st,a),v in point['ALL'].items(): absr.append(dict(protocol=proto,model=model,metric=met,structure=st,aggregator=a,value=v))
        comps=[('A2','A0'),('A2','A1'),('A1','A0'),('A2','A3')]
        reps={g:[] for g in groups}
        for b in range(B):
            cnt=np.bincount(rng.integers(0,len(U),len(U)), minlength=len(U)); w=cnt[uix].astype(float)
            rsel=[rng.integers(0,z['S0'].shape[0]) for z in Z]; qsel=[rng.integers(0,z['R'].shape[0]) for z in Z]
            for g,sub in groups.items():
                if g!='ALL' and b>=400: continue      # subgroup CIs with 400 replicates (cost)
                reps[g].append(scores(w, sub, rsel, qsel))
        for g in groups:
            for met in ['mF1','acc']:
                for st in ['multi','single']:
                    for a,bb in comps:
                        if (a=='A3' or bb=='A3') and st=='single': continue
                        d=np.array([r[(met,st,a)]-r[(met,st,bb)] for r in reps[g]]); d=d[~np.isnan(d)]
                        row=dict(protocol=proto,model=model,group=g,metric=met,structure=st,comparison=f'{a}-{bb}',delta=point[g][(met,st,a)]-point[g][(met,st,bb)],ci_lo=np.percentile(d,2.5),ci_hi=np.percentile(d,97.5),n_boot=len(d))
                        (cells if g=='ALL' else (subg if g in ('mixed','homog') else coh)).append(row)
        print(proto, model, 'done', flush=True)
C=pd.DataFrame(cells); C.to_csv(f'{OUT}/bootstrap_cells.csv',index=False); pd.DataFrame(subg).to_csv(f'{OUT}/bootstrap_subgroups.csv',index=False)
pd.DataFrame(coh).to_csv(f'{OUT}/bootstrap_cohorts.csv',index=False); pd.DataFrame(absr).to_csv(f'{OUT}/absolute_scores.csv',index=False); pd.DataFrame(aucs).to_csv(f'{OUT}/heterogeneity_auc.csv',index=False)
P=C[(C.metric=='mF1')]
def get(pr,m,st,cp): r=P[(P.protocol==pr)&(P.model==m)&(P.structure==st)&(P.comparison==cp)]; return r.iloc[0]
dec=[]; 
for pr in ['SUBJ5','LOCO']:
    for m in ['speed_LR','bio_HGB','magf_LR']:
        for st in ['multi','single']:
            if not ((P.protocol==pr)&(P.model==m)).any(): continue
            a0=get(pr,m,st,'A2-A0'); a1=get(pr,m,st,'A2-A1')
            better=a0 if a0.delta<a1.delta else a1; worse=a1 if better is a0 else a0     # 'better' = comparison vs the stronger baseline (smaller delta)
            dec.append(dict(protocol=pr,model=m,structure=st,beats_both=bool(a0.ci_lo>0 and a1.ci_lo>0),noninferior_to_best=bool(better.ci_lo>=-0.01),superior_to_worst=bool(worse.ci_lo>0),
                            d_vs_walk=a0.delta,ci_vs_walk=[a0.ci_lo,a0.ci_hi],d_vs_subject=a1.delta,ci_vs_subject=[a1.ci_lo,a1.ci_hi]))
D=pd.DataFrame(dec); n=len(D)
verdict='supported' if D.beats_both.sum()>=9 else ('partial_robustness' if (D.noninferior_to_best.sum()>=9 and D.superior_to_worst.all()) else 'not_supported')
json.dump(dict(n_cells=n, n_beats_both=int(D.beats_both.sum()), n_noninferior_to_best=int(D.noninferior_to_best.sum()), n_superior_to_worst=int(D.superior_to_worst.sum()), verdict=verdict, cells=D.to_dict('records')), open(f'{OUT}/decision.json','w'), indent=1, default=float)
print(D.to_string()); print('VERDICT', verdict)
