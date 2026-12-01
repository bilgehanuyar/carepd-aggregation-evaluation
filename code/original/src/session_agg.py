"""H1 pilot: visit/session-aware posterior aggregation vs subject-level aggregation (MoCha#1 style).
Inferred sessions: label-free, ID-free agglomerative clustering of a subject's walks; the distance
threshold is chosen on TRAINING-fold subjects only (maximise ARI to their known session IDs)."""
import sys, os, json, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import *
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
CTX = ['speed_median','cadence_spm','step_len_proxy','trunk_flex_mean','vert_rom','straightness','root_angvel_mean','arm_swing_total','lknee_flex_rom','rknee_flex_rom','spine1_x_mean','neck_x_mean','head_x_mean','lsho_z_mean','rsho_z_mean','duration_s']
THR = [0.5,1.0,1.5,2.0,2.5,3.0,4.0,5.0,6.0,8.0]
def cluster_subject(Z, t):
    if len(Z) < 2: return np.zeros(len(Z), int)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=t, linkage='average').fit_predict(Z)
def infer_sessions(df, Z, rows, t):
    lab = np.empty(len(rows), object)
    for u in df.uid.iloc[rows].unique():
        m = np.where(df.uid.values[rows]==u)[0]; cl = cluster_subject(Z[rows][m], t)
        lab[m] = [f'{u}#{c}' for c in cl]
    return lab
def mean_ari(df, Z, rows, t):
    s=[]
    for u in df.uid.iloc[rows].unique():
        m = rows[df.uid.values[rows]==u]
        if len(m)<2: continue
        s.append(adjusted_rand_score(df.sid.values[m], cluster_subject(Z[m], t)) if df.sid.values[m].tolist().count(df.sid.values[m][0])<len(m) or True else 1)
    return float(np.mean(s))
def inferred_keys(df, folds):
    """For each outer fold: fit scaler on train, pick threshold on train subjects by ARI, cluster test subjects."""
    keys = np.empty(len(df), object); info=[]
    for tr, te in folds:
        imp = SimpleImputer(strategy='median').fit(df.iloc[tr][CTX]); sc = StandardScaler().fit(imp.transform(df.iloc[tr][CTX]))
        Z = sc.transform(imp.transform(df[CTX])) / np.sqrt(len(CTX))
        best = max(THR, key=lambda t: mean_ari(df, Z, tr, t))
        keys[te] = infer_sessions(df, Z, te, best)
        info.append(dict(thr=best, train_ari=mean_ari(df,Z,tr,best), test_ari=mean_ari(df,Z,te,best)))
    return keys, info
if __name__=='__main__':
    df = load_labeled(); models = sys.argv[1].split(',') if len(sys.argv)>1 else ['speed_LR','bio_LR','bio_HGB','bio+meta_LR']
    out=[]
    for proto, seeds in [('SUBJ5',[0,1,2]),('LOCO',[0])]:
        for seed in seeds:
            folds = subject_folds(df,5,seed) if proto=='SUBJ5' else loco_folds(df)
            ikeys, info = inferred_keys(df, folds)
            print(proto, seed, 'inferred-session thr/ARI per fold:', [(i['thr'], round(i['test_ari'],3)) for i in info], 'n inferred', len(set(ikeys)), 'true', df.sid.nunique(), flush=True)
            for model in models:
                f = f'{ROOT}/results/oof/{proto}_{model}_s{seed}.npz'
                if not os.path.exists(f): continue
                P = np.load(f)['P']; y = df.y.values
                aggs = {'walk':P, 'subject':aggregate(P, df.uid), 'session_oracle':aggregate(P, df.sid), 'session_inferred':aggregate(P, ikeys)}
                for a,Q in aggs.items():
                    r = dict(stage='E_H1_session_agg', protocol=proto, seed=seed, model=model, aggregation=a, inductive=True, n_walks=len(df))
                    r.update(metrics(y,Q))
                    lo,hi = cluster_bootstrap(y, Q, df.uid.values, 'mF1_03', B=300, seed=seed); r['mF1_03_ci_lo']=lo; r['mF1_03_ci_hi']=hi
                    for c in LABELED:
                        mk=(df.cohort==c).values; r[f'{c}_mF1_03']=metrics(y[mk],Q[mk])['mF1_03']; r[f'{c}_acc']=metrics(y[mk],Q[mk])['acc']
                    if a=='session_inferred': r['inferred_thr']=str([i['thr'] for i in info]); r['inferred_test_ari']=float(np.mean([i['test_ari'] for i in info]))
                    log_result(r); out.append(r)
                    print(f"  {model:12s} {a:17s} mF1_03={r['mF1_03']:.3f} [{lo:.3f},{hi:.3f}] mF1_02={r['mF1_02']:.3f} acc={r['acc']:.3f} bacc={r['bacc']:.3f} qwk={r['qwk']:.3f}", flush=True)
    pd.DataFrame(out).to_csv(f'{ROOT}/results/h1_session_agg_summary.csv', index=False)
