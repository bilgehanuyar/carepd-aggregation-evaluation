"""H4 stage 1: nested base predictions (fixed-hyperparameter base learners).
For every outer fold: inner participant-independent OOF posteriors on the outer-training part (re-generated here,
never taken from validated_v2), and outer-test posteriors from a model fit on the whole outer-training part.
Output: results/h4_pilot/base/{proto}_{model}_s{seed}_f{k}.npz with tr_idx, P_inner, te_idx, P_test."""
import sys, os, time, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src/v2')
import numpy as np, pandas as pd
from common_v2 import load_labeled_v2, bio_cols, subject_folds, loco_folds, LABELED, ROOT
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
OUT=f'{ROOT}/results/h4_pilot'; os.makedirs(f'{OUT}/base', exist_ok=True)
SP=['speed_median','cadence_spm','step_len_proxy','stride_freq']
def make(model):
    if model=='speed_LR': return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
    if model=='bio_HGB': return make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight='balanced', random_state=0))
    if model=='magf_LR': return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=3000))
def proba(m, X):
    p=m.predict_proba(X); o=np.zeros((len(X),4)); o[:, m.classes_.astype(int)]=p; return o
def load_X(df):
    z=np.load(f'{ROOT}/data/magf_jm.npz', allow_pickle=True)
    key=pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s,w in zip(z['subject'],z['walk'])])
    idx=key.reindex([f'{c}/{s}/{w}' for c,s,w in zip(df.cohort,df.subject,df.walk)]).values.astype(int)
    assert (z['y'][idx]==df.y.values).all()
    return {'speed_LR': df[SP].values.astype(float), 'bio_HGB': df[bio_cols(df)].values.astype(float), 'magf_LR': z['X'][idx].astype(np.float32)}
def inner_folds(d, proto, seed):
    if proto=='LOCO': return [(np.where(d.cohort.values!=c)[0], np.where(d.cohort.values==c)[0]) for c in sorted(d.cohort.unique())]
    return subject_folds(d.reset_index(drop=True), 3, seed+100)
if __name__=='__main__':
    df=load_labeled_v2(); X=load_X(df); y=df.y.values
    models=os.environ.get('H4_MODELS','speed_LR,bio_HGB,magf_LR').split(',')
    plan=[('SUBJ5',s) for s in range(5)]+[('LOCO',0)]
    for model in models:
        for proto, seed in plan:
            folds=subject_folds(df,5,seed) if proto=='SUBJ5' else loco_folds(df)
            for k,(tr,te) in enumerate(folds):
                f=f'{OUT}/base/{proto}_{model}_s{seed}_f{k}.npz'
                if os.path.exists(f): continue
                t0=time.time(); d=df.iloc[tr].reset_index(drop=True); Xtr=X[model][tr]; Pin=np.zeros((len(tr),4))
                for a,b in inner_folds(d, proto, seed): Pin[b]=proba(make(model).fit(Xtr[a], y[tr][a]), Xtr[b])
                Pte=proba(make(model).fit(Xtr, y[tr]), X[model][te])
                np.savez_compressed(f, tr_idx=tr, P_inner=Pin, te_idx=te, P_test=Pte)
                print(model, proto, seed, k, f'{time.time()-t0:.1f}s', flush=True)
    print('ALLDONE', flush=True)
