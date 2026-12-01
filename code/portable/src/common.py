"""Shared protocol code: data loading, session keys, splits, metrics, aggregation. FIXED before model comparison (2026-10-14)."""
import numpy as np, pandas as pd, json, os, time, hashlib
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, mean_absolute_error
from scipy.stats import spearmanr
ROOT=__import__('os').environ['CAREPD_ROOT']+''
LABELED=['3DGait','BMCLab','PD-GaM','T-SDU-PD']
META_COLS=['cohort','subject','walk','uid','updrs','medication','other','fps','error','sess','sid','vert_axis','n_frames30','lnstrides','rn_strides','ln_strides']
def session_key(cohort, walk):
    if cohort=='T-SDU-PD': return walk.split('_')[1]          # PXXX_dayNNN_kkk -> visit day
    if cohort=='BMCLab': return walk.split('_')[1]            # SUBxx_{on|off}_walk_k -> medication state session
    if cohort=='PD-GaM': return walk.split('_wid')[0]         # video/session id
    if cohort=='3DGait': return walk.split('_')[0]            # vidNNNN
    return ''
def load_labeled():
    df = pd.read_parquet(f'{ROOT}/data/features_labeled.parquet')
    df = df[df.updrs.notna()].copy(); df['y']=df.updrs.astype(int)
    df['sess']=[session_key(c,w) for c,w in zip(df.cohort, df.walk)]; df['sid']=df.uid+'|'+df.sess
    return df.reset_index(drop=True)
def bio_cols(df):
    drop=set(META_COLS)|{'y','duration_s'}
    return [c for c in df.columns if c not in drop and df[c].dtype.kind in 'fi']
def subject_folds(df, k=5, seed=0):
    """Participant-independent stratified group k-fold (strata = subject modal label x cohort)."""
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    strat = df.cohort + '_' + df.groupby('uid').y.transform(lambda x: x.mode().iloc[0]).astype(str)
    return [(tr, te) for tr, te in sgk.split(df, strat, groups=df.uid)]
def loco_folds(df):
    return [(np.where(df.cohort!=c)[0], np.where(df.cohort==c)[0]) for c in LABELED]
def aggregate(P, keys):
    """Mean of posteriors within group keys (array-like); returns aggregated posterior per row."""
    P = pd.DataFrame(P); g = P.groupby(np.asarray(keys)).transform('mean'); return g.values
def metrics(y, P, prefix=''):
    yh = P.argmax(1); ev = P @ np.arange(P.shape[1])
    m = {'mF1_03': f1_score(y, yh, labels=[0,1,2,3], average='macro', zero_division=0),
         'mF1_02': f1_score(y, yh, labels=[0,1,2], average='macro', zero_division=0),
         'bacc': balanced_accuracy_score(y, yh), 'acc': float((y==yh).mean()),
         'qwk': cohen_kappa_score(y, yh, weights='quadratic') if len(set(yh))>1 else 0.0,
         'mae': mean_absolute_error(y, yh), 'spearman_ev': spearmanr(y, ev).correlation if np.std(ev)>0 else 0.0}
    return {prefix+k: float(v) for k,v in m.items()}
def cluster_bootstrap(y, P, groups, fn='mF1_03', B=1000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(groups); idx = {g: np.where(groups==g)[0] for g in ug}; vals=[]
    for _ in range(B):
        s = rng.choice(ug, len(ug), replace=True); ii = np.concatenate([idx[g] for g in s])
        vals.append(metrics(y[ii], P[ii])[fn])
    return float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5))
def log_result(row, path=f'{ROOT}/results/experiment_results.csv'):
    row = dict(row); row['timestamp']=time.strftime('%Y-%m-%d %H:%M:%S')
    new = pd.DataFrame([row])
    if os.path.exists(path): new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)   # column-union rewrite (fixes earlier ragged-append bug)
