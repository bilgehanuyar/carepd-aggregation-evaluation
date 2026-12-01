"""H4 summary tables (reads results/h4_pilot outputs; writes h4_tables.md-ready CSVs)."""
import glob, numpy as np, pandas as pd
O=__import__('os').environ['CAREPD_ROOT']+'/results/h4_pilot/'; pd.set_option('display.width',250)
cf=pd.concat([pd.read_csv(f) for f in glob.glob(O+'selected_configs_*.csv')]).drop_duplicates(['protocol','model','seed','fold'])
cf.to_csv(O+'selected_configs.csv',index=False)
cf['choice']=np.where(cf.lam==0,'walk(lam=0)',np.where((cf.lam==1)&np.isinf(cf.tau),'subject(lam=1,tau=inf)','adaptive'))
print(cf.groupby(['protocol','model','choice']).size().unstack(fill_value=0).to_string())
print('inner J gain over walk (mean):', cf.assign(g=cf.J_selected-cf.J_walk).groupby(['protocol','model']).g.mean().round(4).to_dict())
fr=pd.concat([pd.read_csv(f) for f in glob.glob(O+'fold_rows_*.csv')]).drop_duplicates(['protocol','model','seed','fold','cohort']); fr.to_csv(O+'fold_rows.csv',index=False)
A=pd.read_csv(O+'absolute_scores.csv'); T=A.pivot_table(index=['protocol','model','metric','structure'],columns='aggregator',values='value').round(3); T.to_csv(O+'absolute_scores_wide.csv'); print(T.to_string())
C=pd.read_csv(O+'bootstrap_cells.csv'); C=C[C.metric=='mF1']; print(C[['protocol','model','structure','comparison','delta','ci_lo','ci_hi']].round(3).to_string())
S=pd.read_csv(O+'bootstrap_subgroups.csv'); S=S[(S.metric=='acc')&(S.structure=='multi')]; print(S[['protocol','model','group','comparison','delta','ci_lo','ci_hi']].round(3).to_string())
print(pd.read_csv(O+'heterogeneity_auc.csv').round(3).to_string())
import json; d=json.load(open(O+'decision.json')); print({k:d[k] for k in ['n_cells','n_beats_both','n_noninferior_to_best','n_superior_to_worst','verdict']})
