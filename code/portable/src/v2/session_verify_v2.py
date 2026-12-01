"""Empirical check of candidate grouping units vs. label constancy (v2 sample)."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common_v2 import *
df=load_labeled_v2()
df['pdgam_block']=np.where(df.cohort=='PD-GaM', df.uid+'|'+df.walk.str.split('-').str[1], df.uid)
rows=[]
for c in LABELED+['ALL']:
    d=df if c=='ALL' else df[df.cohort==c]
    for unit in ['walk','unit_doc','unit_emp','pdgam_block','uid']:
        if unit=='pdgam_block' and c not in ('PD-GaM','ALL'): continue
        key=d.uid+'|'+d.walk if unit=='walk' else d[unit]
        g=d.groupby(key).y; n=g.ngroups; mixed=int((g.nunique()>1).sum())
        ceil=float(g.agg(lambda s:s.value_counts().iloc[0]).sum()/len(d))
        size=d.groupby(key).size()
        rows.append(dict(cohort=c,unit=unit,n_groups=n,mixed_label_groups=mixed,walk_acc_ceiling_if_constant=round(ceil,4),walks_per_group_median=float(size.median()),share_walks_in_singleton_groups=round(float((size[size==1].sum())/len(d)),3)))
T=pd.DataFrame(rows); T.to_csv(f'{OUT}/session_verification_v2.csv',index=False); print(T.to_string())
