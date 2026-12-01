"""summary_v2: summary tables of validated_v2 results (mean ± sd over seeds)."""
import sys, os, glob; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common_v2 import *
fs=[f for f in glob.glob(f'{OUT}/experiment_results_v2_*.csv')]
R=pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
if len(R):
    R.to_csv(f'{OUT}/experiment_results_v2.csv', index=False)
    M=['mF1_03','mF1_present','mF1_02','bacc','qwk','mae','F1_c3']
    T=R.groupby(['protocol','model','inductive'])[M].agg(['mean','std','count']).round(3); T.to_csv(f'{OUT}/summary_v2.csv'); print(T.to_string())
if os.path.exists(f'{OUT}/aggregation_v2.csv'):
    A=pd.read_csv(f'{OUT}/aggregation_v2.csv'); cols=['mF1_present','acc','qwk']+[f'{c}_mF1_present' for c in LABELED]
    G=A.groupby(['protocol','model','aggregation'])[cols].mean().round(3); G.to_csv(f'{OUT}/aggregation_summary_v2.csv'); print(G.to_string())
    P=pd.read_csv(f'{OUT}/aggregation_paired_v2.csv'); P['ci_below0']=P.ci_hi<0; P['ci_above0']=P.ci_lo>0
    H=P.groupby(['protocol','comparison','metric','model']).agg(delta=('delta','mean'),lo=('ci_lo','mean'),hi=('ci_hi','mean'),n=('seed','count'),n_ci_below0=('ci_below0','sum'),n_ci_above0=('ci_above0','sum')).round(3)
    H.to_csv(f'{OUT}/aggregation_paired_summary_v2.csv'); print(H.to_string())
    Ht=pd.read_csv(f'{OUT}/heterogeneity_v2.csv'); Hs=Ht.groupby(['protocol','group','cohort'])[['n_walks','n_participants','acc_walk','acc_unit_doc','acc_subject']].mean().round(3)
    Hs.to_csv(f'{OUT}/heterogeneity_summary_v2.csv'); print(Hs.to_string())
