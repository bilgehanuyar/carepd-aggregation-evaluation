"""H2 (secondary): how much severity signal remains beyond walking speed, and does speed-residualisation reduce site leakage?
Residualisation: each bio feature regressed on [speed, speed^2, cadence] using TRAINING rows only (per fold).
LR with a-priori fixed C=0.1 (declared before running; no tuning)."""
import sys, os, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import *
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
SP=['speed_median','cadence_spm']
def resid(df, tr, cols):
    imp=SimpleImputer(strategy='median').fit(df.iloc[tr][cols+SP]); A=pd.DataFrame(imp.transform(df[cols+SP]), columns=cols+SP)
    S=np.c_[A.speed_median, A.speed_median**2, A.cadence_spm]; R=A[cols].values.copy()
    lr=LinearRegression().fit(S[tr], R[tr]); return R - lr.predict(S)
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=3000))
def proba(m,X):
    p=m.predict_proba(X); o=np.zeros((len(X),4)); o[:,m.classes_]=p; return o
if __name__=='__main__':
    df=load_labeled(); B=[c for c in bio_cols(df) if c not in SP+['speed_mean','net_disp_speed','step_len_proxy','stride_freq']]
    y=df.y.values
    for proto, seed in [('SUBJ5',0),('LOCO',0)]:
        folds = subject_folds(df,5,seed) if proto=='SUBJ5' else loco_folds(df)
        res={}
        for variant in ['speed_only','bio_nospeed','bio_resid_nospeed','bio_resid+speed']:
            P=np.zeros((len(df),4)); siteP=np.empty(len(df),object)
            for tr,te in folds:
                if variant=='speed_only': X=SimpleImputer(strategy='median').fit(df.iloc[tr][SP]).transform(df[SP])
                elif variant=='bio_nospeed': X=SimpleImputer(strategy='median').fit(df.iloc[tr][B]).transform(df[B])
                else:
                    X=resid(df,tr,B)
                    if variant=='bio_resid+speed': X=np.c_[X, SimpleImputer(strategy='median').fit(df.iloc[tr][SP]).transform(df[SP])]
                m=lr().fit(X[tr],y[tr]); P[te]=proba(m,X[te])
                if proto=='SUBJ5':
                    h=HistGradientBoostingClassifier(max_depth=3,max_iter=150,random_state=0).fit(X[tr],df.cohort.values[tr]); siteP[te]=h.predict(X[te])
            for agg in ['walk','session']:
                Q=P if agg=='walk' else aggregate(P, df.sid)
                r=dict(stage='E_H2_speed', protocol=proto, seed=seed, model=variant+'_LR_C0.1', aggregation=agg, inductive=True, n_walks=len(df), n_features=X.shape[1]); r.update(metrics(y,Q))
                if proto=='SUBJ5' and agg=='walk': r['site_pred_bacc']=balanced_accuracy_score(df.cohort, siteP)
                if proto=='LOCO':
                    for c in LABELED:
                        mk=(df.cohort==c).values; r[f'{c}_mF1_02']=metrics(y[mk],Q[mk])['mF1_02']
                    r['meanCohort_mF1_02']=float(np.mean([r[f'{c}_mF1_02'] for c in LABELED]))
                log_result(r)
                print(proto, variant, agg, 'mF1_03=%.3f mF1_02=%.3f bacc=%.3f qwk=%.3f'%(r['mF1_03'],r['mF1_02'],r['bacc'],r['qwk']), 'site_bacc=%.3f'%r.get('site_pred_bacc',np.nan), 'meanCoh02=%.3f'%r.get('meanCohort_mF1_02',np.nan), flush=True)
