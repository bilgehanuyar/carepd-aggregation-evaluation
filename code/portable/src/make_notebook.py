import nbformat as nbf
nb = nbf.v4.new_notebook(); C=[]
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# CARE-PD Q1 Research — reproducible pipeline
Parkinson gait severity (MDS-UPDRS 3.10, UPDRS_GAIT 0-3) from CARE-PD SMPL motion.
**Rules:** participant-independent splits; no test-label model selection; transductive variants flagged; all seeds reported.
Project folder: MyDrive/CARE_PD_Q1/ (src, results, reports, data). Protocol: reports/research_protocol.md.
Run top to bottom. A CPU runtime is enough for everything except the MotionAGFormer feature extraction (Step 5, GPU strongly recommended, ~5 min on T4).""")
code("""from google.colab import drive; drive.mount('/content/drive')
ROOT=__import__('os').environ['CAREPD_ROOT']+''; RAW='/content/CARE_PD_Q1/data/raw'
import os, sys; sys.path.insert(0, f'{ROOT}/src'); os.chdir(ROOT); print(os.listdir(ROOT))""")
md("## 1. Data (official CARE-PD release, Hugging Face mirror of the Dataverse files; CC BY-NC(-ND) 4.0 — do not redistribute)")
code("""from huggingface_hub import snapshot_download
if not os.path.exists(f'{RAW}/PD-GaM.pkl'):
    snapshot_download('vida-adl/CARE-PD', repo_type='dataset', local_dir=RAW, allow_patterns=['*.pkl','folds/*','folds/**','README.md'], ignore_patterns=['Canonicalized_SMPL_pickles/*'])
print(sorted(os.listdir(RAW)))""")
md("## 2. Dataset audit (participants, labels, duplicates, sessions, confounding)")
code("!python src/audit.py | tail -5\n!python src/audit_report.py")
md("## 3. Interpretable biomechanical features (no SMPL body model needed; betas are zero)")
code("!python src/features.py 3DGait,BMCLab,PD-GaM,T-SDU-PD")
md("## 4. Baselines under the fixed protocol (P-SUBJ5 x3 seeds, P-LOCO). ~25 min on 2 CPUs")
code("!python src/run_baselines.py")
md("""## 5. Learned baseline: frozen MotionAGFormer-S features (official CARE-PD checkpoint, Shen 2026 public extraction code)
GPU recommended. Produces data/magf_jm.npz (joint-mean 512-d per walk). Checkpoint md5 2c0d06b6a60610f080661c46c6f5f231.""")
code("""%%bash
set -e
cd /content
pip -q install smplx gdown
[ -d CARE-PD ] || git clone -q https://github.com/TaatiTeam/CARE-PD.git
[ -d shen_codabench ] || git clone -q https://github.com/jlshen025/codabench.git shen_codabench
python -c "from huggingface_hub import hf_hub_download as h; [h('vida-adl/CARE-PD', f'Canonicalized_SMPL_pickles/{c}_canonical.pkl', repo_type='dataset', local_dir='/content/CARE_PD_Q1/data/raw') for c in ['3DGait','BMCLab','PD-GaM','T-SDU-PD']]"
cd /content/CARE-PD/assets && [ -d Pretrained_checkpoints ] || (gdown -q 1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp && unzip -q -o Pretrained_checkpoints.zip)
A=/content/shen_codabench/mocha/assets
cp /content/CARE-PD/data/preprocessing/common/J_regressor_h36m_correct.npy $A/
cp /content/CARE-PD/assets/Pretrained_checkpoints/motionagformer/motionagformer-s-h36m.pth.tr $A/
python $A/extract_smpl_npz.py --pkl /content/CARE-PD/data/preprocessing/common/body_models/smpl/SMPL_NEUTRAL.pkl --out $A/smpl_neutral_clean.npz
cd /content/shen_codabench/mocha/training/lib && CAREPD_DIR=/content/CARE_PD_Q1/data/raw/Canonicalized_SMPL_pickles python extract_feats.py --views side_glob --min_frames 15 --out /content/feats_magfs_sideglob.npz""")
code("""import numpy as np
z=np.load('/content/feats_magfs_sideglob.npz', allow_pickle=True)
np.savez_compressed(f'{ROOT}/data/magf_jm.npz', X=z['X_side_glob'].astype(np.float32).mean(1).astype(np.float16), cohort=z['cohort'].astype(str), subject=z['subject'].astype(str), walk=z['walk'].astype(str), y=z['y'])""")
code("!python src/magf_probe.py")
md("## 6. H1 — visit/session-aware vs subject-level posterior aggregation; H2 — speed confound")
code("!python src/session_agg.py\n!python src/h2_speed.py\n!python src/visit_model.py   # E2 exploratory: visit-level training\n!python src/paired_stats.py  # paired participant-cluster bootstrap of aggregation effects")
md("## 7. Results tables and figures")
code("!python src/summarize.py")
code("""import pandas as pd; R=pd.read_csv(f'{ROOT}/results/experiment_results.csv')
R.groupby(['stage','protocol','model','aggregation'])[['mF1_03','mF1_02','bacc','qwk']].agg(['mean','std']).round(3)""")
nb['cells']=C
nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
nbf.write(nb, __import__('os').environ['CAREPD_ROOT']+'/notebooks/CARE_PD_Q1_Research.ipynb'); print('notebook written')
