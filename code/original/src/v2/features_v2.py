"""features_v2: recompute the 196 biomechanical features (src/features.py functions, unchanged) for the 4 labeled
cohorts into V2_OUT, and check determinism against the v1 parquet."""
import sys, os, pickle; sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, pandas as pd
from multiprocessing import Pool
from common_v2 import *
import features as F1          # v1 feature code (walk_features, proc); importing it has no side effects
RAW=os.environ.get('V2_RAW','/content/CARE_PD_Q1/data/raw')
if __name__=='__main__':
    os.makedirs(OUT, exist_ok=True); rows=[]
    for c in LABELED:
        d=pickle.load(open(f'{RAW}/{c}.pkl','rb')); jobs=[(c,s,w,v) for s,ws in d.items() for w,v in ws.items()]
        with Pool(2) as p: rows+=p.map(F1.proc, jobs, chunksize=16)
        print(c, len(jobs), flush=True)
    df=pd.DataFrame(rows); out=f'{OUT}/features_labeled_v2.parquet'; df.to_parquet(out); print('saved', out, df.shape, 'errors', int(df.get('error',pd.Series(dtype=str)).notna().sum()))
    v1=f'{ROOT}/data/features_labeled.parquet'
    if os.path.exists(v1):
        a=pd.read_parquet(v1).set_index(['cohort','subject','walk']); b=df.set_index(['cohort','subject','walk'])
        com=a.index.intersection(b.index); cols=[c for c in a.columns if a[c].dtype.kind=='f' and c in b.columns]
        diff=np.nanmax(np.abs(a.loc[com,cols].values-b.loc[com,cols].values)); print('determinism vs v1: common walks', len(com), 'max abs diff', float(diff))
