
"""POST-HOC exploratory (NOT in frozen plan; not used for the decision).
(a) primary adjusted model excluding 3DGait (2-walk participants, where subject accuracy of a mixed participant is capped at 0.5);
(b) ceiling headroom: modal share vs walk-level accuracy in mixed participants."""
import numpy as np, pandas as pd
OUT=__import__('os').environ['CAREPD_ROOT']+'/results/Z1_confounder_analysis'
def ols(d,yc,xc):
    X=[np.ones(len(d)),d[xc].values.astype(float),d['logn'].values]
    for c in sorted(d.cohort.unique())[1:]: X.append((d.cohort==c).values.astype(float))
    X=np.column_stack(X); return np.linalg.lstsq(X,d[yc].values,rcond=None)[0][1]
rows=[]
for proto in ['SUBJ5','LOCO']:
    d=pd.read_csv(f'{OUT}/participant_deltas_{proto}.csv',index_col=0)
    d=d[(d.n>=2)&d.cohort.isin(['BMCLab','T-SDU-PD'])]
    rng=np.random.default_rng(20261014); b=ols(d,'dacc','mixed'); bs=[]
    G=[g.index.values for _,g in d.groupby('cohort')]
    for _ in range(2000):
        bd=d.loc[np.concatenate([rng.choice(g,len(g)) for g in G])]
        bs.append(ols(bd,'dacc','mixed') if bd.mixed.nunique()==2 else np.nan)
    lo,hi=np.nanpercentile(bs,[2.5,97.5])
    rows.append(dict(protocol=proto,analysis='posthoc_a excl 3DGait (BMCLab+T-SDU-PD)',n=len(d),n_mixed=int(d.mixed.sum()),estimate=b,lo=lo,hi=hi))
    dm=pd.read_csv(f'{OUT}/participant_deltas_{proto}.csv',index_col=0); dm=dm[(dm.n>=2)&(dm.mixed==1)]
    for c,g in dm.groupby('cohort'):
        rows.append(dict(protocol=proto,analysis='posthoc_b headroom mixed: modal_share - acc_walk',cohort=c,n=len(g),
             modal_share=g.modal.mean(),acc_walk=g.acc_walk.mean(),acc_subj=g.acc_subj.mean(),
             frac_walk_above_ceiling=(g.acc_walk>g.modal).mean()))
r=pd.DataFrame(rows); r.to_csv(OUT+'/posthoc_exploratory.csv',index=False); print(r.round(3).to_string())
