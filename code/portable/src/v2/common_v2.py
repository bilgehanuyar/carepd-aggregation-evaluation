"""common_v2: corrected protocol utilities (validated_v2). v1 code (src/common.py) is kept unchanged.
Changes vs v1:
 - walks named 'Trimmed_*' are excluded (the official CARE-PD BMCLab datareader ignores them); v1 included 2 such walks.
 - aggregation units are defined from documented annotation units, not from a generic session parser:
     unit_doc : PD-GaM = recording (subject-block-recordingID; 4 segments of one gait trial, GAITGen/CARE-PD docs);
                BMCLab = participant x medication state (CARE-PD: 'labels per participant in each medication state',
                taken from the 'medication' field, fixing the v1 parse error on 'Trimmed_' names);
                T-SDU-PD and 3DGait = the walk itself (CARE-PD: 'annotated with per walk UPDRS-gait').
     unit_emp : empirical, NOT documented: T-SDU-PD = recording day (dayNNN), 3DGait = video id (= participant).
 - metrics add mF1_present (macro-F1 over the classes present in y_true) because mF1_03 is capped at 0.75 on
   cohorts without class 3; per-class F1 reported.
Splits (StratifiedGroupKFold by participant; LOCO) are identical in definition to v1."""
import numpy as np, pandas as pd, os, time
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, mean_absolute_error
from scipy.stats import spearmanr
ROOT=os.environ.get('V2_ROOT',__import__('os').environ['CAREPD_ROOT']+''); OUT=os.environ.get('V2_OUT', f'{ROOT}/results/validated_v2')
FEATURES=os.environ.get('V2_FEATURES', f'{ROOT}/data/features_labeled.parquet')
def env_list(name, default): v=os.environ.get(name); return [x for x in v.split(',')] if v else default
LABELED=['3DGait','BMCLab','PD-GaM','T-SDU-PD']
NONFEAT={'cohort','subject','walk','uid','updrs','medication','other','fps','error','sess','sid','vert_axis','n_frames30','ln_strides','rn_strides','y','duration_s','unit_doc','unit_emp','trimmed'}
def units(c, w, uid, med):
    if c=='PD-GaM': u=w.split('_wid')[0]; return f'{uid}|{u}', f'{uid}|{u}'
    if c=='BMCLab': return f'{uid}|{med}', f'{uid}|{med}'
    if c=='T-SDU-PD': return f'{uid}|{w}', f'{uid}|'+w.split('_')[1]
    if c=='3DGait': return f'{uid}|{w}', f'{uid}|'+w.split('_')[0]
    raise ValueError(c)
def load_labeled_v2(path=None, drop_trimmed=True):
    path = path or FEATURES
    df=pd.read_parquet(path); df=df[df.updrs.notna()].copy(); df['y']=df.updrs.astype(int)
    df['trimmed']=df.walk.str.lower().str.startswith('trimmed')
    if drop_trimmed: df=df[~df.trimmed]
    U=[units(c,w,u,m) for c,w,u,m in zip(df.cohort,df.walk,df.uid,df.medication)]
    df['unit_doc']=[a for a,b in U]; df['unit_emp']=[b for a,b in U]
    return df.sort_values(['cohort','subject','walk']).reset_index(drop=True)
def bio_cols(df): return [c for c in df.columns if c not in NONFEAT and df[c].dtype.kind in 'fi']
def subject_folds(df, k=5, seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    strat = df.cohort + '_' + df.groupby('uid').y.transform(lambda x: x.mode().iloc[0]).astype(str)
    return [(tr, te) for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(df, strat, groups=df.uid)]
def loco_folds(df): return [(np.where(df.cohort!=c)[0], np.where(df.cohort==c)[0]) for c in LABELED]
def aggregate(P, keys): return pd.DataFrame(P).groupby(np.asarray(keys)).transform('mean').values
def metrics(y, P, prefix=''):
    y=np.asarray(y); yh=P.argmax(1); ev=P@np.arange(P.shape[1]); pres=sorted(set(y.tolist()))
    f=f1_score(y,yh,labels=[0,1,2,3],average=None,zero_division=0)
    m={'mF1_03':f.mean(), 'mF1_02':f[:3].mean(), 'mF1_present':f1_score(y,yh,labels=pres,average='macro',zero_division=0),
       'F1_c0':f[0],'F1_c1':f[1],'F1_c2':f[2],'F1_c3':f[3],'bacc':balanced_accuracy_score(y,yh),'acc':float((y==yh).mean()),
       'qwk':cohen_kappa_score(y,yh,weights='quadratic') if len(set(yh))>1 and len(set(y))>1 else 0.0,'mae':mean_absolute_error(y,yh),
       'spearman_ev':spearmanr(y,ev).correlation if np.std(ev)>0 and np.std(y)>0 else 0.0}
    return {prefix+k: float(v) for k,v in m.items()}
def log_result(row, path=f'{OUT}/experiment_results_v2.csv'):
    row=dict(row); row['timestamp']=time.strftime('%Y-%m-%d %H:%M:%S'); new=pd.DataFrame([row])
    if os.path.exists(path): new=pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)
