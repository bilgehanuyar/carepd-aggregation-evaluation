"""V2 validation audit of the v1 pipeline (no model training).
1) participant-disjointness of every split used in v1; 2) recompute every v1 D_baseline metric from saved OOF
posteriors and compare to experiment_results.csv; 3) metric edge cases; 4) session-key parsing errors."""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src')
from common import *   # v1 code, unchanged
OUT = os.environ.get('V2_OUT', f'{ROOT}/results/validated_v2'); os.makedirs(OUT, exist_ok=True)
df = load_labeled(); rep = {}
bad = 0; nf = 0
for seed in range(5):
    for tr, te in subject_folds(df, 5, seed):
        nf += 1; bad += len(set(df.uid.values[tr]) & set(df.uid.values[te]))
for tr, te in loco_folds(df):
    nf += 1; bad += len(set(df.uid.values[tr]) & set(df.uid.values[te])) + len(set(df.cohort.values[tr]) & set(df.cohort.values[te]))
rep['split_overlap_participants'] = int(bad); rep['n_splits_checked'] = nf
cover = all(np.sort(np.concatenate([te for _, te in subject_folds(df,5,s)])).tolist() == list(range(len(df))) for s in range(3))
rep['each_walk_tested_exactly_once'] = bool(cover)
R = pd.read_csv(f'{ROOT}/results/experiment_results.csv'); D = R[R.stage=='D_baseline']; diffs = []
for _, r in D.iterrows():
    f = f"{ROOT}/results/oof/{r.protocol}_{r.model}_s{int(r.seed)}.npz"
    if not os.path.exists(f): diffs.append((r.protocol, r.model, r.seed, r.aggregation, 'missing')); continue
    P = np.load(f)['P']; Q = P if r.aggregation=='walk' else aggregate(P, df.sid if r.aggregation=='session' else df.uid)
    m = metrics(df.y.values, Q)
    for k in ['mF1_03','mF1_02','bacc','qwk','mae']:
        if abs(m[k]-float(r[k])) > 1e-6: diffs.append((r.protocol, r.model, int(r.seed), r.aggregation, k, float(r[k]), m[k]))
rep['csv_rows_checked'] = int(len(D)); rep['csv_metric_mismatches'] = len(diffs); rep['mismatch_examples'] = [str(x) for x in diffs[:10]]
from sklearn.metrics import f1_score
ex = {}
for c in LABELED:
    m = (df.cohort==c).values; yy = df.y.values[m]
    ex[c] = dict(classes_present=sorted(set(yy.tolist())), perfect_pred_mF1_03=f1_score(yy, yy, labels=[0,1,2,3], average='macro', zero_division=0))
rep['mF1_03_on_cohort_with_perfect_predictions'] = ex
bad_keys = df[(df.cohort=='BMCLab') & (df.sess != df.medication)][['subject','walk','sess','medication']]
rep['bmclab_session_key_mismatch'] = bad_keys.to_dict('records')
rep['walks_named_trimmed'] = df[df.walk.str.lower().str.contains('trimmed')].walk.tolist()
json.dump(rep, open(f'{OUT}/audit_checks_v1.json','w'), indent=1, default=str); print(json.dumps(rep, indent=1, default=str))
