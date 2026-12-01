"""Stage 1 of the reproducibility backup: COPY-ONLY archiving of CARE_PD_Q1 artifacts into
CARE_PD_Q1/Reproducibility_Backup/, plus regeneration (no training) of split/fold assignment files and environment info.
Originals are never modified, moved or deleted (sha256 of every source file is checked before and after)."""
import os, sys, shutil, hashlib, json, glob, subprocess, platform, time
import numpy as np, pandas as pd

R = '/content/drive/MyDrive/CARE_PD_Q1'
BK = R + '/Reproducibility_Backup'
CN = '/content/drive/MyDrive/Colab Notebooks'
assert not os.path.exists(BK), 'backup folder already exists; refusing to overwrite'
os.makedirs(BK)

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def walk_files(root, skip_dirs=('__pycache__', 'Reproducibility_Backup')):
    out = []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in skip_dirs]
        out += [os.path.join(dp, f) for f in fn if not f.endswith('.pyc')]
    return sorted(out)

src_all = walk_files(R)
before = {p: sha(p) for p in src_all}
log = []

def cp(src, dst_rel):
    dst = os.path.join(BK, dst_rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst); log.append((src, dst_rel))

def cptree(src_dir, dst_rel):
    for p in walk_files(src_dir):
        cp(p, os.path.join(dst_rel, os.path.relpath(p, src_dir)))

# 01 code, 02 notebooks, 06 results, 09 figures/configs, 10 reports
cptree(R + '/src', '01_code/src')
cptree(R + '/notebooks', '02_notebooks/project_notebooks')
for f in ['Untitled6.ipynb', 'Untitled7.ipynb']:
    if os.path.exists(f'{CN}/{f}'): cp(f'{CN}/{f}', f'02_notebooks/colab_executor_notebooks/{f}')
cptree(R + '/results', '06_results/results')
cptree(R + '/figures', '09_figures_configs/figures')
cptree(R + '/configs', '09_figures_configs/configs')
cptree(R + '/reports', '10_reports/reports')
# 07 PRIVATE derived features (license: derived from CC BY-NC-ND data; not for shareable ZIP)
cptree(R + '/data', '07_PRIVATE_derived_features/data')
# 08 PRIVATE third-party assets used (not redistributed in shareable ZIP)
TP = '/content/CARE-PD'
for rel in ['assets/Pretrained_checkpoints/motionagformer/motionagformer-s-h36m.pth.tr',
            'data/preprocessing/common/J_regressor_h36m_correct.npy']:
    if os.path.exists(f'{TP}/{rel}'): cp(f'{TP}/{rel}', f'08_PRIVATE_third_party_assets/{os.path.basename(rel)}')
# 05 logs (ephemeral runtime logs + project logs)
for p in sorted(glob.glob('/content/*.log')) + ['/content/dl.py']:
    if os.path.exists(p): cp(p, f'05_logs/colab_runtime_logs/{os.path.basename(p)}')
cp(R + '/reports/run_log.md', '05_logs/run_log_v1.md')
cp(R + '/results/validated_v2/run_log_v2.md', '05_logs/run_log_v2.md')
for z in ['Z1_confounder_analysis', 'Z2_ceiling_analysis']:
    cp(f'{R}/results/{z}/run_log.txt', f'05_logs/{z}_run_log.txt')

# 03 splits (regenerated deterministically from the project code; no training)
sys.path.insert(0, R + '/src/v2'); os.environ['V2_ROOT'] = R
from common_v2 import load_labeled_v2, subject_folds, loco_folds, LABELED
SP = BK + '/03_splits'; os.makedirs(SP)
ver = {}
for tag, drop in [('v2', True), ('v1_definition_incl_trimmed', False)]:
    df = load_labeled_v2(drop_trimmed=drop)
    a = df[['cohort', 'subject', 'walk', 'uid', 'unit_doc', 'unit_emp']].copy()
    seeds = range(5) if tag == 'v2' else range(3)
    for s in seeds:
        f = np.full(len(df), -1)
        for k, (tr, te) in enumerate(subject_folds(df, 5, s)): f[te] = k
        a[f'SUBJ5_fold_seed{s}'] = f
    f = np.full(len(df), -1)
    for k, (tr, te) in enumerate(loco_folds(df)): f[te] = k
    a['LOCO_fold'] = f; a['LOCO_test_cohort'] = [LABELED[i] for i in f]
    a.to_csv(f'{SP}/walk_fold_assignment_{tag}_NO_LABELS.csv', index_label='row')
    ver[tag + '_n_walks'] = len(a)
    if tag == 'v2':
        ix = pd.read_csv(R + '/results/validated_v2/oof/index_v2.csv')
        ver['v2_row_order_matches_oof_index'] = bool((ix.walk.values == a.walk.values).all() and (ix.uid.values == a.uid.values).all())
        # cross-check with stored H4 outer folds
        chk = {}
        for p in sorted(glob.glob(R + '/results/h4_pilot/agg/SUBJ5_*_s*.npz')):
            z = np.load(p, allow_pickle=True); s = int(p.split('_s')[-1].split('.')[0])
            chk[os.path.basename(p)] = bool((z['fold'] == a[f'SUBJ5_fold_seed{s}'].values).all())
        ver['h4_stored_folds_match_regenerated'] = chk
        su = df.groupby('uid').agg(cohort=('cohort', 'first'), n_walks=('walk', 'size')).reset_index()
        su.to_csv(f'{SP}/participant_id_list_v2.csv', index=False)
json.dump(ver, open(f'{SP}/split_verification.json', 'w'), indent=2)
for p in sorted(glob.glob(R + '/results/h4_pilot/base/*.npz'))[:0]: pass  # H4 inner/outer indices are already in 06_results (base/*.npz: tr_idx, te_idx)

# 04 environment
EN = BK + '/04_environment'; os.makedirs(EN)
run = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
open(f'{EN}/pip_freeze_cpu_runtime.txt', 'w').write(run('pip freeze'))
import sklearn, scipy
info = dict(captured_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), python=sys.version, platform=platform.platform(),
            cpu_count=os.cpu_count(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
            note='Captured from the same persistent Colab CPU runtime (Untitled6) that executed all CPU experiments. '
                 'The temporary T4 GPU runtime used for MotionAGFormer feature extraction was released; its package list was NOT recorded.')
for mod in ['torch', 'pyarrow', 'huggingface_hub', 'gdown', 'smplx', 'nbformat', 'nbconvert', 'matplotlib']:
    try: info[mod] = __import__(mod).__version__
    except Exception as e: info[mod] = f'not importable: {e}'
info['nvidia_smi'] = run('nvidia-smi -L') or 'no GPU in this runtime'
info['lscpu'] = run('lscpu | head -15'); info['meminfo'] = run('head -2 /proc/meminfo')
json.dump(info, open(f'{EN}/environment_info.json', 'w'), indent=2)
prov = {}
prov['CARE-PD_github'] = dict(url='https://github.com/TaatiTeam/CARE-PD', commit=run('cd /content/CARE-PD && git log -1 --format=%H').strip(), license='MIT (code)')
prov['shen_codabench'] = dict(url='https://github.com/jlshen025/codabench', commit=run('cd /content/shen_codabench && git log -1 --format=%H').strip(), license='MIT')
try:
    from huggingface_hub import HfApi
    i = HfApi().dataset_info('vida-adl/CARE-PD')
    prov['CARE-PD_hf_dataset'] = dict(repo='vida-adl/CARE-PD', revision_sha_at_archiving=i.sha, last_modified=str(i.last_modified), license_tag='cc-by-nc-nd-4.0',
                                      note='Revision was not pinned at download time (14 Oct 2026); last_modified precedes the download, so this is presumed to be the revision used. Verify with raw_data_sha256.csv.')
except Exception as e: prov['CARE-PD_hf_dataset'] = str(e)
prov['pretrained_checkpoint'] = dict(file='motionagformer-s-h36m.pth.tr', md5=run('md5sum /content/CARE-PD/assets/Pretrained_checkpoints/motionagformer/motionagformer-s-h36m.pth.tr').split()[0] if os.path.exists(TP) else None,
                                     source='CARE-PD Pretrained_checkpoints.zip via gdown id 1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp')
prov['J_regressor'] = dict(md5=run(f'md5sum {TP}/data/preprocessing/common/J_regressor_h36m_correct.npy').split()[0] if os.path.exists(TP) else None)
json.dump(prov, open(f'{EN}/third_party_provenance.json', 'w'), indent=2)
rows = []
for p in sorted(walk_files('/content/CARE_PD_Q1/data/raw')):
    rows.append(dict(file=os.path.relpath(p, '/content/CARE_PD_Q1/data/raw'), bytes=os.path.getsize(p), sha256=sha(p)))
pd.DataFrame(rows).to_csv(f'{EN}/raw_data_sha256.csv', index=False)

# integrity: originals unchanged
after = {p: sha(p) for p in src_all}
assert before == after, 'source files changed!'
pd.DataFrame(log, columns=['source', 'backup_relpath']).to_csv(BK + '/copy_log.csv', index=False)
print('copied', len(log), 'files; originals unchanged:', before == after); print(json.dumps(ver, indent=1))
