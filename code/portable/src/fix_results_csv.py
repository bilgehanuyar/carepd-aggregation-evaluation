"""One-off repair: log_result() appended rows with differing column sets under a single header. Rebuild with explicit
per-row key orders (identical to the dict insertion orders in the generating scripts). Raw file kept as experiment_results_raw.csv."""
import csv, shutil, pandas as pd
P=__import__('os').environ['CAREPD_ROOT']+'/results/experiment_results.csv'; shutil.copy(P, P.replace('.csv','_raw.csv'))
L=['3DGait','BMCLab','PD-GaM','T-SDU-PD']; MET=['mF1_03','mF1_02','bacc','acc','qwk','mae','spearman_ev']
D_BASE=['stage','protocol','seed','model','aggregation','inductive','n_walks','n_subjects','n_features','train_sec','inner_C']
H=['stage','protocol','seed','model','aggregation','inductive','n_walks']; H8=H+['n_features']
ORD={('D_baseline',19): D_BASE+MET+['timestamp'],
     ('D_baseline',32): D_BASE+MET+[f'{c}_{m}' for c in L for m in ['mF1_03','mF1_02','bacc']]+['meanCohort_mF1_02','timestamp'],
     ('E_H1_session_agg',25): H+MET+['mF1_03_ci_lo','mF1_03_ci_hi']+[f'{c}_{m}' for c in L for m in ['mF1_03','acc']]+['timestamp'],
     ('E_H1_session_agg',27): H+MET+['mF1_03_ci_lo','mF1_03_ci_hi']+[f'{c}_{m}' for c in L for m in ['mF1_03','acc']]+['inferred_thr','inferred_test_ari','timestamp'],
     ('E_H2_speed',17): H8+MET+['site_pred_bacc','timestamp'], ('E_H2_speed',16): H8+MET+['timestamp'],
     ('E_H2_speed',21): H8+MET+[f'{c}_mF1_02' for c in L]+['meanCohort_mF1_02','timestamp'],
     ('E2_visit_training',16): H8+MET+['timestamp'], ('E2_visit_training',21): H8+MET+[f'{c}_mF1_02' for c in L]+['meanCohort_mF1_02','timestamp']}
rows=list(csv.reader(open(P)))[1:]; out=[]
for r in rows:
    k=ORD[(r[0],len(r))]; assert len(k)==len(r), (r[0],len(r)); out.append(dict(zip(k,r)))
df=pd.DataFrame(out); df.to_csv(P, index=False); print(df.shape); print(df.groupby('stage').size())
