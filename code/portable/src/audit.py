"""CARE-PD dataset audit. Reads official pickles; writes walk-level and cohort-level audit tables."""
import pickle, hashlib, collections, json, os, sys
import numpy as np, pandas as pd
RAW = '/content/CARE_PD_Q1/data/raw'
OUT = __import__('os').environ['CAREPD_ROOT']+''
COHORTS = ['3DGait','BMCLab','PD-GaM','T-SDU-PD','DNE','E-LC','KUL-DT-T','T-LTC','T-SDU']
rows = []
for c in COHORTS:
    d = pickle.load(open(f'{RAW}/{c}.pkl','rb'))
    for sid, walks in d.items():
        for wid, w in walks.items():
            pose = np.asarray(w['pose']); trans = np.asarray(w['trans'])
            h = hashlib.md5(np.ascontiguousarray(pose[:, :66].astype(np.float32)).tobytes()).hexdigest()
            rows.append(dict(cohort=c, subject=str(sid), walk=str(wid), uid=f'{c}/{sid}',
                T=pose.shape[0], pose_dim=pose.shape[1] if pose.ndim==2 else -1, trans_dim=trans.shape[-1],
                fps=w.get('fps'), updrs=w.get('UPDRS_GAIT'), medication=w.get('medication'), other=w.get('other'),
                nan=bool(np.isnan(pose).any() or np.isnan(trans).any()), beta_nonzero=bool(np.any(np.asarray(w.get('beta',0))!=0)),
                dur_s=pose.shape[0]/float(w.get('fps') or np.nan),
                path_len=float(np.linalg.norm(np.diff(trans[:, [0,1,2]],axis=0),axis=1).sum()), md5=h, keys=','.join(sorted(w.keys()))))
    del d
df = pd.DataFrame(rows)
df.to_csv(f'{OUT}/results/audit_walks.csv', index=False)
print(df.groupby('cohort').agg(subjects=('uid','nunique'), walks=('walk','size'), fps=('fps', lambda x: sorted(set(x))), T_med=('T','median'), T_min=('T','min'), T_max=('T','max'), dur_med=('dur_s','median'), pose_dim=('pose_dim', lambda x: sorted(set(x)))).to_string())
print('keys:', df['keys'].unique())
print('NaN walks:', df.nan.sum(), ' beta nonzero:', df.beta_nonzero.sum())
dups = df[df.duplicated('md5', keep=False)]
print('duplicate pose hashes:', len(dups), 'walks;', dups.groupby('md5').cohort.apply(lambda x: tuple(sorted(set(x)))).value_counts().to_dict())
print('label presence per cohort:'); print(df.assign(has=df.updrs.notna()).groupby('cohort').has.agg(['sum','size']).to_string())
print(pd.crosstab(df.cohort, df.updrs.fillna(-1).astype(int)).to_string())
print('medication values:'); print(pd.crosstab(df.cohort, df.medication.fillna('None').astype(str)).to_string())
print('other values (top):'); print(df.groupby('cohort').other.apply(lambda x: x.astype(str).value_counts().head(6).to_dict()).to_string())
