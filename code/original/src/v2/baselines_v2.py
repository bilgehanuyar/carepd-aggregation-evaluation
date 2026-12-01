"""validated_v2 baselines (handcrafted). Same models/recipes as v1 run_baselines.py, re-run on the v2 sample
(Trimmed walks excluded). LR C chosen ONLY by inner CV on training data (inner LOCO for P-LOCO, inner 3-fold
participant CV for P-SUBJ5), selection metric = mF1_present (fix: v1 used mF1_03). Seeds: P-SUBJ5 0-4 (bio_LR 0-2, slow),
P-LOCO deterministic. Writes OOF to results/validated_v2/oof and rows to experiment_results_v2_baselines.csv."""
import sys, os, time, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common_v2 import *
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
CSV=f'{OUT}/experiment_results_v2_baselines.csv'; K=4
def proba(m, X):
    p=m.predict_proba(X); o=np.zeros((len(X),K)); o[:, m.classes_.astype(int)]=p; return o
def make(kind, C=1.0):
    if kind=='LR': return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=3000))
    return make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight='balanced', random_state=0))
def inner_C(d, cols, proto, seed):
    d=d.reset_index(drop=True)
    folds=[(np.where(d.cohort!=c)[0], np.where(d.cohort==c)[0]) for c in d.cohort.unique()] if proto=='LOCO' else subject_folds(d,3,seed+100)
    best=None
    for C in [0.01,0.1,1.0]:
        P=np.zeros((len(d),K))
        for a,b in folds: P[b]=proba(make('LR',C).fit(d.loc[a,cols], d.y[a]), d.loc[b,cols])
        s=metrics(d.y.values,P)['mF1_present']
        if best is None or s>best[1]: best=(C,s)
    return best[0]
def run(df, proto, folds, model, cols, seed):
    P=np.zeros((len(df),K)); y=df.y.values; Cs=[]
    for tr,te in folds:
        if model=='majority': P[te, np.bincount(y[tr],minlength=K).argmax()]=1; continue
        if model=='cohort_prior':
            for c in set(df.cohort.values[te]):
                m=df.cohort.values[tr]==c; idx=te[df.cohort.values[te]==c]
                P[idx, np.bincount(y[tr][m] if m.any() else y[tr],minlength=K).argmax()]=1
            continue
        kind=model.split('_')[-1]; C=inner_C(df.iloc[tr], cols, proto, seed) if kind=='LR' else None; Cs.append(C)
        P[te]=proba(make(kind, C or 1.0).fit(df.iloc[tr][cols], y[tr]), df.iloc[te][cols])
    return P, Cs
if __name__=='__main__':
    df=load_labeled_v2(); B=bio_cols(df); SP=['speed_median','cadence_spm','step_len_proxy','stride_freq']
    os.makedirs(f'{OUT}/oof', exist_ok=True); df[['cohort','subject','walk','uid','unit_doc','unit_emp','y']].to_csv(f'{OUT}/oof/index_v2.csv', index=False)
    print('v2 sample', len(df), 'walks', df.uid.nunique(), 'participants; bio features', len(B), flush=True)
    seeds=[int(x) for x in env_list('V2_SEEDS',['0','1','2','3','4'])]; protos=env_list('V2_PROTOCOLS',['SUBJ5','LOCO'])
    plan=[('SUBJ5',s) for s in seeds if 'SUBJ5' in protos]+([('LOCO',0)] if 'LOCO' in protos else [])
    allm={'majority':[], 'cohort_prior':[], 'speed_LR':SP, 'bio_HGB':B, 'bio_LR':B}; models={k:allm[k] for k in env_list('V2_MODELS',list(allm))}
    for proto, seed in plan:
        folds=subject_folds(df,5,seed) if proto=='SUBJ5' else loco_folds(df)
        for model, cols in models.items():
            if proto=='LOCO' and model=='cohort_prior': continue
            if model=='bio_LR' and proto=='SUBJ5' and seed>2: continue
            t0=time.time(); P,Cs=run(df, proto, folds, model, cols, seed)
            np.savez_compressed(f'{OUT}/oof/{proto}_{model}_s{seed}.npz', P=P)
            r=dict(stage='v2_baseline', protocol=proto, seed=seed, model=model, aggregation='walk', inductive=True, n_walks=len(df), n_features=len(cols), inner_C=str(Cs), sec=round(time.time()-t0,1))
            r.update(metrics(df.y.values,P)); log_result(r, CSV)
            print(proto, seed, model, 'mF1_03=%.3f mF1_present=%.3f qwk=%.3f'%(r['mF1_03'],r['mF1_present'],r['qwk']), Cs, f"{r['sec']}s", flush=True)
    print('ALLDONE', flush=True)
