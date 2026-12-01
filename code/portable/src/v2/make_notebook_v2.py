import nbformat as nbf, sys
nb=nbf.v4.new_notebook(); C=[]
md=lambda s: C.append(nbf.v4.new_markdown_cell(s)); code=lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# CARE-PD Q1 — validated pipeline (v2)
Reproduces the **validated_v2** analysis from a clean Colab session, top to bottom.
* RUN_MODE='full' : full re-run (CPU ~40 min; MAGF re-extraction needs GPU, else cached features are used and re-extraction is checked on a subset).
* RUN_MODE='smoke': same cells, 1 seed / 2 models / 3 walks per cohort for MAGF re-extraction; outputs go to results/validated_v2/notebook_smoke_run.
v1 files are never modified: every v2 script writes under V2_OUT.""")
code("""import os, sys, subprocess
RUN_MODE = os.environ.get('RUN_MODE', 'full')          # 'full' or 'smoke'
if not os.path.isdir('/content/drive/MyDrive'):
    from google.colab import drive; drive.mount('/content/drive')
ROOT=__import__('os').environ['CAREPD_ROOT']+''; RAW='/content/CARE_PD_Q1/data/raw'
os.environ['V2_ROOT']=ROOT; os.environ['V2_RAW']=RAW
os.environ['V2_OUT']=f'{ROOT}/results/validated_v2' + ('/notebook_smoke_run' if RUN_MODE=='smoke' else '')
os.makedirs(os.environ['V2_OUT'], exist_ok=True)
if RUN_MODE=='smoke': os.environ.update(V2_SEEDS='0', V2_MODELS='majority,speed_LR,bio_HGB', V2_PROTOCOLS='SUBJ5,LOCO', V2_MAGF_LIMIT='3')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'   # avoids thread over-subscription on 2 vCPU
V2=f'{ROOT}/src/v2'; print(RUN_MODE, os.environ['V2_OUT'])""")
md("## 1. Dependencies")
code("""subprocess.run('pip -q install smplx gdown huggingface_hub', shell=True, check=True)
import torch, sklearn, numpy, pandas, smplx; print('torch', torch.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'cuda', torch.cuda.is_available())""")
md("## 2. Official data (Hugging Face mirror of the Borealis Dataverse release; CC BY-NC(-ND) 4.0, do not redistribute)")
code("""from huggingface_hub import snapshot_download
snapshot_download('vida-adl/CARE-PD', repo_type='dataset', local_dir=RAW, allow_patterns=['*.pkl','folds/*','folds/**','README.md'], ignore_patterns=['Canonicalized_SMPL_pickles/*'])
from huggingface_hub import hf_hub_download
for c in ['3DGait','BMCLab','PD-GaM','T-SDU-PD']: hf_hub_download('vida-adl/CARE-PD', f'Canonicalized_SMPL_pickles/{c}_canonical.pkl', repo_type='dataset', local_dir=RAW)
print(sorted(os.listdir(RAW)))""")
md("## 3. Audit, annotation-unit verification, v1 consistency checks")
code("""!cd {V2} && python audit_v2.py
!cd {V2} && python audit_checks.py | head -30""")
md("## 4. Biomechanical features (v1 code) + determinism check against the stored v1 features")
code("""!cd {V2} && python features_v2.py
os.environ['V2_FEATURES']=os.environ['V2_OUT']+'/features_labeled_v2.parquet'
!cd {V2} && python session_verify_v2.py""")
md("## 5. Handcrafted baselines (participant-independent 5-fold x seeds, LOCO)")
code("!cd {V2} && python baselines_v2.py")
md("## 6. Frozen MotionAGFormer-S features: assets (md5-checked), re-extraction check, probe with fixed inner normalisation")
code("""%%bash
set -e
cd /content
[ -d CARE-PD ] || git clone -q https://github.com/TaatiTeam/CARE-PD.git
[ -d shen_codabench ] || git clone -q https://github.com/jlshen025/codabench.git shen_codabench
cd /content/CARE-PD/assets && ( [ -d Pretrained_checkpoints ] || (gdown -q 1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp && unzip -q -o Pretrained_checkpoints.zip) )
A=/content/shen_codabench/mocha/assets
cp /content/CARE-PD/data/preprocessing/common/J_regressor_h36m_correct.npy $A/
cp /content/CARE-PD/assets/Pretrained_checkpoints/motionagformer/motionagformer-s-h36m.pth.tr $A/
python $A/extract_smpl_npz.py --pkl /content/CARE-PD/data/preprocessing/common/body_models/smpl/SMPL_NEUTRAL.pkl --out $A/smpl_neutral_clean.npz""")
code("""os.environ['V2_CANON']=RAW+'/Canonicalized_SMPL_pickles'
if RUN_MODE=='full' and torch.cuda.is_available(): os.environ['V2_MAGF_LIMIT']='0'
!cd {V2} && python magf_extract_check.py
if os.environ.get('V2_MAGF_LIMIT')=='0':   # full GPU re-extraction -> use the fresh features
    import numpy as np; z=np.load(os.environ['V2_OUT']+'/magf_reextract_limit0.npz', allow_pickle=True)
    np.savez_compressed(os.environ['V2_OUT']+'/magf_jm_v2.npz', X=z['X_side_glob'].astype(np.float32).mean(1).astype(np.float16), cohort=z['cohort'].astype(str), subject=z['subject'].astype(str), walk=z['walk'].astype(str), y=z['y'])
    os.environ['V2_MAGF']=os.environ['V2_OUT']+'/magf_jm_v2.npz'
!cd {V2} && python magf_v2.py""")
md("## 7. Aggregation re-analysis (walk / documented unit / empirical unit / subject / random control) and summaries")
code("""!cd {V2} && python agg_v2.py | tail -3
!cd {V2} && python summary_v2.py""")
nb['cells']=C; nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
nbf.write(nb, __import__('os').environ['CAREPD_ROOT']+'/notebooks/CARE_PD_Q1_Validated.ipynb'); print('written')
