"""audit_v2: dataset audit written to V2_OUT (v1 audit.py wrote to fixed paths and ran on import)."""
import sys, os, pickle, hashlib; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common_v2 import *
RAW=os.environ.get('V2_RAW','/content/CARE_PD_Q1/data/raw')
COH=['3DGait','BMCLab','PD-GaM','T-SDU-PD','DNE','E-LC','KUL-DT-T','T-LTC','T-SDU']
if __name__=='__main__':
    os.makedirs(OUT, exist_ok=True); rows=[]
    for c in COH:
        d=pickle.load(open(f'{RAW}/{c}.pkl','rb'))
        for s,ws in d.items():
            for w,v in ws.items():
                p=np.asarray(v['pose']); t=np.asarray(v['trans'])
                rows.append(dict(cohort=c,subject=str(s),walk=str(w),uid=f'{c}/{s}',T=p.shape[0],fps=v['fps'],updrs=v['UPDRS_GAIT'],medication=v['medication'],other=v['other'],
                    nan=bool(np.isnan(p).any() or np.isnan(t).any()),md5=hashlib.md5(np.ascontiguousarray(p[:,:66].astype(np.float32)).tobytes()).hexdigest()))
        del d
    A=pd.DataFrame(rows); A.to_csv(f'{OUT}/audit_walks_v2.csv',index=False)
    L=A[A.updrs.notna()]
    print('walks',len(A),'participants',A.uid.nunique(),'labeled walks',len(L),'labeled participants',L.uid.nunique(),'NaN',int(A.nan.sum()))
    print('trimmed labeled walks:', int(L.walk.str.lower().str.startswith('trimmed').sum()))
    tp=A[A.cohort=='T-SDU-PD']; ts=A[A.cohort=='T-SDU']; print('T-SDU-PD motions found in T-SDU:', int(tp.md5.isin(ts.md5).sum()),'/',len(tp))
    print(pd.crosstab(L.cohort, L.updrs.astype(int)).to_string())
