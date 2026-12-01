"""Summary tables (mean ± std over seeds) and figures from results/experiment_results.csv."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT=__import__('os').environ['CAREPD_ROOT']+''; R=pd.read_csv(f'{ROOT}/results/experiment_results.csv')
R=R.drop_duplicates(subset=['stage','protocol','seed','model','aggregation'], keep='last')
M=['mF1_03','mF1_02','bacc','acc','qwk','mae']
T=R.groupby(['stage','protocol','model','aggregation','inductive'])[M].agg(['mean','std','count']).round(3)
T.to_csv(f'{ROOT}/results/summary_table.csv'); print(T.to_string())
L=R[(R.protocol=='LOCO')&(R.stage=='D_baseline')]
cols=[c for c in L.columns if c.endswith('_mF1_02') and not c.startswith('meanCohort')]
if len(L): 
    P=L.groupby(['model','aggregation'])[cols+['meanCohort_mF1_02']].mean().round(3); P.to_csv(f'{ROOT}/results/loco_per_cohort.csv'); print(P.to_string())
# Figure 1: aggregation unit effect
COL={'walk':'#2a78d6','session':'#1baf7a','session_oracle':'#1baf7a','subject':'#eb6834','session_inferred':'#eda100'}
D=R[R.stage=='D_baseline']; models=[m for m in ['speed_LR','bio_LR','bio_HGB','bio+meta_LR','magf_focal','magf_focal_tc'] if m in D.model.unique()]
fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,facecolor='#fcfcfb')
for ax,proto in zip(axes,['SUBJ5','LOCO']):
    w=0.26; x=np.arange(len(models))
    for k,agg in enumerate(['walk','session','subject']):
        g=D[(D.protocol==proto)&(D.aggregation==agg)].groupby('model').mF1_03.agg(['mean','std']).reindex(models)
        b=ax.bar(x+(k-1)*w, g['mean'], w-0.02, yerr=g['std'].fillna(0), color=COL[agg], label={'walk':'walk (none)','session':'session/visit','subject':'subject (MoCha#1 style)'}[agg], capsize=2)
        for xi,v in zip(x+(k-1)*w, g['mean']): ax.text(xi, v+0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=7, color='#52514e')
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=25, ha='right', fontsize=8); ax.set_title({'SUBJ5':'Participant-independent 5-fold (3 seeds)','LOCO':'Leave-one-cohort-out'}[proto], fontsize=10)
    ax.axhline(0.148, color='#8a8984', lw=1, ls='--'); ax.text(len(models)-0.5, 0.155, 'majority', fontsize=7, color='#52514e', ha='right')
    ax.spines[['top','right']].set_visible(False); ax.set_facecolor('#fcfcfb')
axes[0].set_ylabel('walk-level macro-F1 (classes 0-3)'); axes[0].legend(fontsize=8, frameon=False, loc='upper left')
plt.tight_layout(); os.makedirs(f'{ROOT}/figures',exist_ok=True); plt.savefig(f'{ROOT}/figures/fig1_aggregation_unit.png', dpi=200); print('fig1 saved')
