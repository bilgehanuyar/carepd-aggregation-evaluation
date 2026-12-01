"""Stage D baselines under fixed protocols (P-SUBJ5 x3 seeds, P-LOCO). Inductive only. Usage: python run_baselines.py"""
import sys, os, time, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import *
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
K=4
def proba_full(clf, X):
    p = clf.predict_proba(X); out = np.zeros((len(X),K)); out[:, clf.classes_.astype(int)] = p; return out
def make(model, C=1.0):
    if model.endswith('LR'): return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=3000))
    if model.endswith('HGB'): return make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight='balanced', random_state=0))
def inner_select_C(df, tr, cols, protocol, seed):
    """Choose LR C using ONLY training data: inner LOCO over training cohorts (P-LOCO) or inner 3-fold subject CV (P-SUBJ)."""
    d = df.iloc[tr].reset_index(drop=True)
    if protocol=='LOCO': folds=[(np.where(d.cohort!=c)[0], np.where(d.cohort==c)[0]) for c in d.cohort.unique()]
    else: folds=subject_folds(d, k=3, seed=seed+100)
    best=None
    for C in [0.01, 0.1, 1.0]:
        P=np.zeros((len(d),K))
        for a,b in folds:
            m=make('LR',C).fit(d.loc[a,cols], d.y[a]); P[b]=proba_full(m, d.loc[b,cols])
        s=metrics(d.y.values, P)['mF1_03']
        if best is None or s>best[1]: best=(C,s)
    return best[0]
def run(df, protocol, folds, model, cols, seed, extra=None):
    P=np.zeros((len(df),K)); t0=time.time(); chosen=[]
    for tr,te in folds:
        ytr=df.y.values[tr]
        if model=='majority':
            P[te, np.bincount(ytr,minlength=K).argmax()]=1; continue
        if model=='cohort_prior':
            for c in df.cohort.iloc[te].unique():
                m = df.cohort.values[tr]==c; idx = te[df.cohort.values[te]==c]
                lab = np.bincount(ytr[m],minlength=K).argmax() if m.any() else np.bincount(ytr,minlength=K).argmax()
                P[idx, lab]=1
            continue
        C = inner_select_C(df, tr, cols, protocol, seed) if model.endswith('LR') else None; chosen.append(C)
        m=make(model, C or 1.0).fit(df.iloc[tr][cols], ytr); P[te]=proba_full(m, df.iloc[te][cols])
    return P, time.time()-t0, chosen
if __name__=='__main__':
    df=load_labeled(); B=bio_cols(df)
    SPEED=['speed_median','cadence_spm','step_len_proxy','stride_freq']
    df_c = pd.get_dummies(df.cohort, prefix='coh').astype(float); df=pd.concat([df, df_c],axis=1); COH=list(df_c.columns)
    META=['duration_s','fps']
    os.makedirs(f'{ROOT}/results/oof', exist_ok=True)
    print('n walks', len(df), 'subjects', df.uid.nunique(), 'sessions', df.sid.nunique(), 'bio features', len(B), flush=True)
    json.dump({'bio_cols':B,'speed_cols':SPEED,'meta_cols':META}, open(f'{ROOT}/configs/feature_sets.json','w'), indent=1)
    plan=[]
    for seed in [0,1,2]: plan.append(('SUBJ5', seed, subject_folds(df,5,seed)))
    plan.append(('LOCO', 0, loco_folds(df)))
    models={'majority':[], 'cohort_prior':[], 'meta_LR':META+COH, 'meta_nocohort_LR':META, 'speed_LR':SPEED, 'bio_LR':B, 'bio_HGB':B, 'bio+meta_LR':B+META}
    for proto, seed, folds in plan:
        for model, cols in models.items():
            if proto=='LOCO' and model in ('cohort_prior','meta_LR'): continue
            P, sec, chosen = run(df, proto, folds, model, cols, seed)
            np.savez_compressed(f'{ROOT}/results/oof/{proto}_{model}_s{seed}.npz', P=P, idx=df.index.values)
            for agg in ['walk','session','subject']:
                Q = P if agg=='walk' else aggregate(P, df.sid if agg=='session' else df.uid)
                row=dict(stage='D_baseline', protocol=proto, seed=seed, model=model, aggregation=agg, inductive=True, n_walks=len(df), n_subjects=df.uid.nunique(), n_features=len(cols), train_sec=round(sec,1), inner_C=str(chosen) if chosen else '')
                row.update(metrics(df.y.values, Q))
                if proto=='LOCO':
                    for c in LABELED:
                        mk=(df.cohort==c).values; mm=metrics(df.y.values[mk], Q[mk]); row[f'{c}_mF1_03']=mm['mF1_03']; row[f'{c}_mF1_02']=mm['mF1_02']; row[f'{c}_bacc']=mm['bacc']
                    row['meanCohort_mF1_02']=float(np.mean([row[f'{c}_mF1_02'] for c in LABELED]))
                log_result(row)
            print(proto, seed, model, 'walk mF1_03=%.3f'%metrics(df.y.values,P)['mF1_03'], 'sess=%.3f'%metrics(df.y.values,aggregate(P,df.sid))['mF1_03'], 'subj=%.3f'%metrics(df.y.values,aggregate(P,df.uid))['mF1_03'], f'{sec:.0f}s', flush=True)
