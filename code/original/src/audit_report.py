"""Builds dataset_audit.csv (cohort-level) and confounding statistics."""
import sys, os, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import *
from scipy.stats import chi2_contingency, spearmanr, kruskal
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
A = pd.read_csv(f'{ROOT}/results/audit_walks.csv')
A['labeled']=A.updrs.notna()
dupT = A[A.cohort=='T-SDU'].md5.isin(A[A.cohort=='T-SDU-PD'].md5)
rows=[]
for c,g in A.groupby('cohort'):
    L=g[g.labeled]
    r=dict(cohort=c, participants=g.uid.nunique(), walks=len(g), labeled_participants=L.uid.nunique(), labeled_walks=len(L),
           fps=int(g.fps.iloc[0]), frames_median=int(g['T'].median()), frames_min=int(g['T'].min()), frames_max=int(g['T'].max()),
           dur_s_median=round(g.dur_s.median(),2), dur_s_min=round(g.dur_s.min(),2), walks_per_participant_median=float(g.groupby('uid').size().median()),
           walks_per_participant_min=int(g.groupby('uid').size().min()), walks_per_participant_max=int(g.groupby('uid').size().max()),
           medication=';'.join(f'{k}:{v}' for k,v in g.medication.fillna('NA').value_counts().items()), other=';'.join(f'{k}:{v}' for k,v in g.other.fillna('NA').value_counts().items()),
           nan_walks=int(g.nan.sum()), within_cohort_duplicate_motion=int(g.md5.duplicated().sum()),
           motion_also_in_other_cohort=int(g.md5.isin(A[A.cohort!=c].md5).sum()))
    for k in range(4): r[f'updrs_{k}']=int((L.updrs==k).sum())
    rows.append(r)
T=pd.DataFrame(rows); tot=T.sum(numeric_only=True); tot['cohort']='TOTAL(raw sum)'; T=pd.concat([T,pd.DataFrame([tot])])
T.to_csv(f'{ROOT}/results/dataset_audit.csv', index=False); print(T.to_string())
print('unique participants if T-SDU P001-P014 == T-SDU-PD P001-P014:', A.uid.nunique()-14)
df=load_labeled()
ct=pd.crosstab(df.cohort, df.y); chi2,p,dof,_=chi2_contingency(ct); V=np.sqrt(chi2/(ct.values.sum()*(min(ct.shape)-1)))
print('cohort x label (walk) chi2=%.1f p=%.2e Cramers V=%.3f'%(chi2,p,V))
S=df.groupby('sid').agg(cohort=('cohort','first'), y=('y','first'))
ct2=pd.crosstab(S.cohort,S.y); chi2,p,dof,_=chi2_contingency(ct2); print('cohort x label (session) chi2=%.1f p=%.2e V=%.3f'%(chi2,p,np.sqrt(chi2/(ct2.values.sum()*(min(ct2.shape)-1)))))
print('label proportions by cohort (walk):'); print((ct.T/ct.sum(1)).T.round(3).to_string())
# site predictability from biomechanical features (participant-grouped CV)
B=bio_cols(df); sgk=StratifiedGroupKFold(5,shuffle=True,random_state=0); yh=np.empty(len(df),object)
for tr,te in sgk.split(df, df.cohort, groups=df.uid):
    m=HistGradientBoostingClassifier(max_depth=3,max_iter=200,random_state=0).fit(df.iloc[tr][B], df.cohort.iloc[tr]); yh[te]=m.predict(df.iloc[te][B])
print('cohort predictable from bio features (grouped 5-fold) balanced acc = %.3f (chance 0.25)'%balanced_accuracy_score(df.cohort, yh))
for f in ['speed_median','cadence_spm','step_len_proxy','arm_swing_total','trunk_flex_mean','knee_rom_asym','lstride_time_cv']:
    rho=spearmanr(df[f],df.y,nan_policy='omit').correlation
    within=np.nanmean([spearmanr(g[f],g.y,nan_policy='omit').correlation for _,g in df.groupby('cohort')])
    print(f'{f:18s} spearman vs UPDRS pooled={rho:+.3f}  mean within-cohort={within:+.3f}  cohort medians={df.groupby("cohort")[f].median().round(2).to_dict()}')
