"""E2 pilot (declared after baselines, before running): VISIT-LEVEL TRAINING.
Each training visit (session) -> one sample = mean of its walks' features (label = visit majority label).
Prediction: test visit mean feature -> posterior broadcast to its walks. Control = identical model trained on walks
(with test-time visit aggregation of posteriors). Same features, same a-priori fixed hyperparameters (LR C=0.1, balanced;
HGB depth3/200it). Inductive; session IDs come from walk-ID metadata (known at a clinic visit)."""
import sys, os, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import *
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
def mk(kind):
    if kind=='LR': return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=4000))
    return make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight='balanced', random_state=0))
def proba(m,X):
    p=m.predict_proba(X); o=np.zeros((len(X),4)); o[:,m.classes_.astype(int)]=p; return o
if __name__=='__main__':
    df=load_labeled(); y=df.y.values
    z=np.load(f'{ROOT}/data/magf_jm.npz', allow_pickle=True); key=pd.Series(np.arange(len(z['walk'])), index=[f'{s}/{w}' for s,w in zip(z['subject'],z['walk'])])
    MAG=z['X'][key.reindex([f'{c}/{s}/{w}' for c,s,w in zip(df.cohort,df.subject,df.walk)]).values.astype(int)].astype(np.float32)
    FS={'speed':df[['speed_median','cadence_spm','step_len_proxy','stride_freq']].values, 'bio':df[bio_cols(df)].values, 'magf':MAG}
    vmaj = df.groupby('sid').y.agg(lambda s: s.value_counts().index[0])
    for proto, seeds in [('SUBJ5',[0,1,2]),('LOCO',[0])]:
        for seed in seeds:
            folds = subject_folds(df,5,seed) if proto=='SUBJ5' else loco_folds(df)
            for fs, kind in [('speed','LR'),('bio','LR'),('bio','HGB'),('magf','LR')]:
                X=FS[fs]; Pw=np.zeros((len(df),4)); Pv=np.zeros((len(df),4))
                for tr,te in folds:
                    m=mk(kind).fit(X[tr],y[tr]); Pw[te]=aggregate(proba(m,X[te]), df.sid.values[te])          # walk-trained + visit-agg
                    sid_tr=df.sid.values[tr]; V=pd.DataFrame(X[tr]).groupby(sid_tr).mean(); yv=vmaj.loc[V.index].values
                    mv=mk(kind).fit(V.values,yv)
                    Vt=pd.DataFrame(X[te]).groupby(df.sid.values[te]).mean(); pv=pd.DataFrame(proba(mv,Vt.values), index=Vt.index)
                    Pv[te]=pv.loc[df.sid.values[te]].values
                for name,P in [(f'{fs}_{kind}_walktrain_visitagg',Pw),(f'{fs}_{kind}_visittrain',Pv)]:
                    np.savez_compressed(f'{ROOT}/results/oof/{proto}_{name}_s{seed}.npz', P=P)
                    r=dict(stage='E2_visit_training', protocol=proto, seed=seed, model=name, aggregation='session', inductive=True, n_walks=len(df), n_features=X.shape[1]); r.update(metrics(y,P))
                    if proto=='LOCO':
                        for c in LABELED:
                            mk_=(df.cohort==c).values; r[f'{c}_mF1_02']=metrics(y[mk_],P[mk_])['mF1_02']
                        r['meanCohort_mF1_02']=float(np.mean([r[f'{c}_mF1_02'] for c in LABELED]))
                    log_result(r); print(proto, seed, f'{name:30s}', 'mF1_03=%.3f mF1_02=%.3f bacc=%.3f qwk=%.3f'%(r['mF1_03'],r['mF1_02'],r['bacc'],r['qwk']), 'meanCoh02=%.3f'%r.get('meanCohort_mF1_02',np.nan), flush=True)
