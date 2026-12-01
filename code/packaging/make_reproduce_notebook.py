"""Generates CARE_PD_Reproduce.ipynb (no outputs stored)."""
import sys, nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# CARE-PD manuscript — reproducibility notebook (`CARE_PD_Reproduce.ipynb`)

Manuscript: *Subject-level posterior aggregation in multi-site Parkinsonian gait severity benchmarks: its cost is associated with within-participant label heterogeneity* (manuscript v1).

The notebook runs top to bottom in Google Colab. Choose one mode in the configuration cell:

| `MODE` | What it does | Needs | Typical time |
|---|---|---|---|
| `'quick'` | Re-creates Tables 2–6 and S1–S4 and Figures 3, 4, 5 and S1 from the aggregate results shipped in this package. Compares them with the archived manuscript tables (exact values) and figures (pixels). Checks 458 numbers quoted in the manuscript (any last-digit rounding slip in the manuscript is listed separately). | Only this public package | 1–2 min, CPU |
| `'quick_private'` | Everything in `quick`, then **re-computes Z1–Z4 from the archived out-of-fold predictions** with the original seeds and bootstrap sizes. Compares every output file with the stored results, then re-creates all tables and figures, including Figures 1–2 and Table 1. | Private inputs (labels, out-of-fold predictions, features), see `REPRODUCIBILITY_LIMITATIONS.md` | ~30–60 min, CPU |
| `'full'` | Data download → audit → features → baselines → MotionAGFormer features and heads → H4 → Z1–Z4 → tables and figures. Results are compared with the published numbers within tolerances; they are **not** expected to be bit-identical (see limitations). | CARE-PD download (licence), third-party code and checkpoint, a GPU for MotionAGFormer feature re-extraction, several hours | hours |

**Test status (see `README_REPRODUCE.md`, section 6):**
- `quick` and `quick_private` were executed end to end on 15 Oct 2026, each in a new kernel (`jupyter nbconvert --execute`, empty environment) on a newly assigned Colab CPU runtime. Results are in `test_reports/`.
- In `quick_private`, every re-computed Z1–Z4 output was identical to the stored results, with one exception. The bootstrap intervals of the semi-synthetic illustration (Table S1, Figure S1) vary slightly between runs because they depend on Python's hash seed; their point estimates are identical (see `REPRODUCIBILITY_LIMITATIONS.md`, C7).
- `full` was **not** executed end to end as part of the packaging. Its cells call the same scripts that produced the study results, but the end-to-end run has not been re-tested.

**Data licence.** CARE-PD is distributed under CC BY-NC-ND 4.0 (Dataverse record; the GitHub page says CC BY-NC 4.0, so apply the stricter one).
- Do not redistribute the data or per-walk derived files.
- This package contains no clinical data, no labels and no per-walk or per-participant predictions.

Nothing in this notebook writes into the package folder or into an existing project folder. All outputs go to `WORK`.
''')
md('## 0. Configuration')
code(r'''
import os, sys, glob, json, shutil, zipfile, subprocess, time, platform
MODE = 'quick'            # 'quick' | 'quick_private' | 'full'
PKG = None                # folder of the extracted public package; None = auto-detect
PRIVATE_ROOT = None       # folder with the private inputs in the original project layout (data/, results/validated_v2/oof/, results/Z*/)
WORK = '/content/carepd_repro_work'   # all outputs go here (must not exist yet, or set RESUME=True)
CONFIRM_FULL = False      # MODE='full' only runs if this is True (long, needs data licence acceptance)
RESUME = False

# --- locate the package ---
cands = [PKG, os.getcwd(), '/content/CARE_PD_Reproducibility_v2_public',
         '/content/drive/MyDrive/CARE_PD_Q1/Reproducibility_v2/CARE_PD_Reproducibility_v2_public']
if PKG is None and os.path.exists('/content/CARE_PD_Reproducibility_v2_public.zip') and not os.path.exists('/content/CARE_PD_Reproducibility_v2_public'):
    zipfile.ZipFile('/content/CARE_PD_Reproducibility_v2_public.zip').extractall('/content')
PKG = next((c for c in cands if c and os.path.exists(os.path.join(c, 'README_REPRODUCE.md')) and os.path.isdir(os.path.join(c, 'results_aggregate'))), None)
assert PKG, 'Package not found: upload CARE_PD_Reproducibility_v2_public.zip to /content or set PKG.'
PKG = os.path.abspath(PKG)
if MODE != 'quick' and PRIVATE_ROOT is None and os.path.isdir('/content/drive/MyDrive/CARE_PD_Q1/results/validated_v2/oof'):
    PRIVATE_ROOT = '/content/drive/MyDrive/CARE_PD_Q1'      # the authors' private project folder (read-only use)
if os.path.exists(WORK) and not RESUME: raise SystemExit(f'{WORK} exists; choose a new WORK folder or set RESUME=True')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, f'{PKG}/code')
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'   # as in the study runs
print('MODE', MODE, '| PKG', PKG, '| PRIVATE_ROOT', PRIVATE_ROOT, '| WORK', WORK)
STATUS = {}
''')
md('## 1. Environment and package integrity')
code(r'''
import importlib
pins = {l.split('==')[0].strip().lower(): l.split('==')[1].strip() for l in open(f'{PKG}/requirements.txt') if '==' in l and not l.startswith('#')}
rows = []
for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'pyarrow', 'torch', 'huggingface_hub', 'smplx', 'gdown']:
    mod = {'scikit-learn': 'sklearn'}.get(name, name)
    try: v = importlib.import_module(mod).__version__
    except Exception as e: v = f'not importable ({type(e).__name__})'
    rows.append((name, v, pins.get(name.lower(), '-'), 'OK' if pins.get(name.lower(), v).split('+')[0] == str(v).split('+')[0] else 'DIFFERS'))
print('python', sys.version.split()[0], platform.platform())
for r in rows: print('%-16s installed %-24s pinned %-14s %s' % r)
env_record = dict(python=sys.version, platform=platform.platform(), packages={r[0]: r[1] for r in rows}, mode=MODE, time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
json.dump(env_record, open(f'{WORK}/environment_this_run.json', 'w'), indent=2)
# the 'quick' modes need only numpy/pandas/matplotlib (preinstalled on Colab). For exact pins run:
#   !pip install -r {PKG}/requirements.txt
from repro_pipeline import verify_sums
V = verify_sums(PKG); print(V.status.value_counts().to_string())
assert (V.status == 'OK').all(), V[V.status != 'OK']
STATUS['package_integrity'] = f'{len(V)} files, all SHA-256 OK'
''')
md(r'''
## 2. Data access (needed only for `quick_private` and `full`)

| Item | Source | Licence / access |
|---|---|---|
| CARE-PD (4 labelled cohorts: 3DGait, BMCLab, PD-GaM, T-SDU-PD) | Hugging Face `vida-adl/CARE-PD` (mirror of Borealis Dataverse doi:10.5683/SP3/TWIKMK) | CC BY-NC-ND 4.0; non-commercial; no redistribution |
| CARE-PD code (data readers, SMPL model, checkpoint link) | github.com/TaatiTeam/CARE-PD @ `9bc22b02` | MIT (code); SMPL model under its own licence |
| MoCha #1 code (official post-processing, feature extractor) | github.com/jlshen025/codabench @ `a3c7ad5d` | MIT |
| MotionAGFormer-S checkpoint | CARE-PD `Pretrained_checkpoints.zip` (gdown id `1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp`), md5 `2c0d06b6…` | third-party |
| Out-of-fold predictions, labels, derived features used in the paper | **not public** (derived from licensed clinical data); see `REPRODUCIBILITY_LIMITATIONS.md` | on request, subject to the CARE-PD licence |

The data revision was not pinned at download time. The study files can be checked against `environment/study_runtime_2026-10-14/raw_data_sha256.csv`.
''')
code(r'''
RAW = f'{WORK}/raw'
if MODE == 'full' and CONFIRM_FULL:
    subprocess.run('pip -q install smplx gdown huggingface_hub', shell=True, check=True)
    from huggingface_hub import snapshot_download, hf_hub_download
    snapshot_download('vida-adl/CARE-PD', repo_type='dataset', local_dir=RAW, allow_patterns=['*.pkl', 'folds/*', 'folds/**', 'README.md'],
                      ignore_patterns=['Canonicalized_SMPL_pickles/*'])
    for c in ['3DGait', 'BMCLab', 'PD-GaM', 'T-SDU-PD']:
        hf_hub_download('vida-adl/CARE-PD', f'Canonicalized_SMPL_pickles/{c}_canonical.pkl', repo_type='dataset', local_dir=RAW)
    import pandas as pd
    from repro_pipeline import sha256
    ref = pd.read_csv(f'{PKG}/environment/study_runtime_2026-10-14/raw_data_sha256.csv')
    fcol = [c for c in ref.columns if 'sha' not in c.lower()][0]; hcol = [c for c in ref.columns if 'sha' in c.lower()][0]
    chk = []
    for _, r in ref.iterrows():
        cand = glob.glob(f'{RAW}/**/{os.path.basename(str(r[fcol]))}', recursive=True)
        chk.append('MISSING' if not cand else ('OK' if sha256(cand[0]) == r[hcol] else 'DIFFERENT'))
    print('raw data vs study checksums:', pd.Series(chk).value_counts().to_dict())
    STATUS['raw_data_checksums'] = pd.Series(chk).value_counts().to_dict()
else:
    print('skipped (MODE != full or CONFIRM_FULL is False)')
''')
md(r'''
## 3. Quick verification from the saved aggregate results (all modes)
Re-creates the manuscript tables and Figures 3, 4, 5 and S1 by executing the corresponding blocks of the original figure script `code/portable/manuscript/make_figs.py`. It then compares them with the archived versions and checks every number quoted in the manuscript.
''')
code(r'''
import pandas as pd, numpy as np
from repro_quick import run_checks, regenerate_public, compare_tables, compare_pngs
Q = f'{WORK}/quick'
os.makedirs(Q, exist_ok=True)
os.environ['CAREPD_ROOT'] = f'{PKG}/results_aggregate'      # required by portable scripts; not written to
chk = run_checks(f'{PKG}/results_aggregate', f'{Q}/manuscript_value_checks.csv')
print('manuscript value checks:', chk.status.value_counts().to_dict())
regen = f'{Q}/regenerated'
figs = regenerate_public(f'{PKG}/code/portable/manuscript/make_figs.py', f'{PKG}/results_aggregate', regen)
tabs = sorted(os.path.basename(p) for p in glob.glob(f'{regen}/tables/*.csv'))
T = compare_tables(f'{regen}/tables', f'{PKG}/manuscript/tables', tabs); print(T.to_string(index=False))
pngs = sorted(os.path.basename(p) for p in glob.glob(f'{regen}/figures/*.png'))
F = compare_pngs(f'{regen}/figures', f'{PKG}/manuscript/figures', pngs); print(F.to_string(index=False))
T.to_csv(f'{Q}/table_comparison.csv', index=False); F.to_csv(f'{Q}/figure_comparison.csv', index=False)
fails = chk[~chk.status.isin(['PASS', 'MANUSCRIPT_ROUNDING_DISCREPANCY'])]
if len(fails): print(fails.to_string())
slips = chk[chk.status == 'MANUSCRIPT_ROUNDING_DISCREPANCY']
if len(slips): print('Printed manuscript values that differ from the correctly rounded result value by one unit in the last digit (correct them in the text):'); print(slips[['check', 'manuscript_value', 'recomputed']].to_string())
STATUS['quick_value_checks'] = chk.status.value_counts().to_dict()
STATUS['quick_tables'] = T.status.value_counts().to_dict(); STATUS['quick_figures'] = F.status.value_counts().to_dict()
assert len(fails) == 0 and (T.status == 'IDENTICAL').all() and F.status.isin(['PIXEL_IDENTICAL', 'NEAR_IDENTICAL']).all()
print('QUICK VERIFICATION PASSED')
''')
code(r'''
from IPython.display import Image, display
for p in sorted(glob.glob(f'{Q}/regenerated/figures/*.png')): print(os.path.basename(p)); display(Image(p, width=800))
''')
md(r'''
## 4. Private quick verification: re-compute Z1–Z4 from the archived out-of-fold predictions (`quick_private`)

The scripts used here are the path-portable copies of the original analysis scripts; see `code/PATCHES.md`. The run uses:
- the frozen analysis plans (the scripts check their SHA-256 before running);
- the original seeds and bootstrap sizes.

Every output file is compared with the stored study results; identical values are expected. Inputs are copied from `PRIVATE_ROOT` into a sandbox, and `PRIVATE_ROOT` is only read.
''')
code(r'''
from repro_pipeline import setup_sandbox, clone, run_z_pipeline, compare_csv_dirs, Z_OUTPUT_FILES, SHEN_URL, SHEN_COMMIT, run
if MODE in ('quick_private',) or (MODE == 'full' and CONFIRM_FULL and PRIVATE_ROOT):
    assert PRIVATE_ROOT and os.path.isdir(f'{PRIVATE_ROOT}/results/validated_v2/oof'), 'PRIVATE_ROOT with results/validated_v2/oof is required'
    SB = f'{WORK}/sandbox_private'
    setup_sandbox(PKG, SB, oof_dir=f'{PRIVATE_ROOT}/results/validated_v2/oof',
                  features=f'{PRIVATE_ROOT}/data/features_labeled.parquet', magf=f'{PRIVATE_ROOT}/data/magf_jm.npz')
    SHEN = f'{WORK}/shen_codabench'; print('shen commit', clone(SHEN_URL, SHEN_COMMIT, SHEN))
    LOG = f'{WORK}/private_rerun.log'
    t = run_z_pipeline(SB, f'{SHEN}/mocha/code', LOG); print('runtime (s):', {k: round(v) for k, v in t.items()})
    STATUS['private_runtime_s'] = {k: round(v) for k, v in t.items()}
    CMP = compare_csv_dirs(f'{SB}/results', f'{PRIVATE_ROOT}/results', Z_OUTPUT_FILES); print(CMP.to_string(index=False))
    a = np.load(f'{SB}/results/Z3_replication/predicted_labels_PRIVATE.npz'); b = np.load(f'{PRIVATE_ROOT}/results/Z3_replication/predicted_labels_PRIVATE.npz')
    z3_same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files); print('Z3 predicted labels identical:', z3_same)
    dec_same = {s: json.load(open(f'{SB}/results/{s}/decision.json')) == json.load(open(f'{PRIVATE_ROOT}/results/{s}/decision.json'))
                for s in ['Z1_confounder_analysis', 'Z2_ceiling_analysis', 'Z3_replication']}; print('decision.json identical:', dec_same)
    CMP.to_csv(f'{WORK}/private_rerun_comparison.csv', index=False)
    # all tables and figures (incl. Fig. 1-2, Table 1) from the re-computed results. Table 2 and Table 6 come from the
    # baseline and H4 stages (not re-run here), so their aggregate inputs are taken from the package:
    for rel in ['validated_v2/summary_v2.csv', 'h4_pilot/absolute_scores_wide.csv']:
        os.makedirs(os.path.dirname(f'{SB}/results/{rel}'), exist_ok=True); shutil.copy(f'{PKG}/results_aggregate/{rel}', f'{SB}/results/{rel}')
    env = dict(CAREPD_ROOT=SB, MV1_OUT=f'{SB}/manuscript_regenerated')
    run([sys.executable, 'make_figs.py'], f'{SB}/code_fig', env, LOG)
    tabs = sorted(os.path.basename(p) for p in glob.glob(f'{SB}/manuscript_regenerated/tables/*.csv'))
    ref_tab = f'{PRIVATE_ROOT}/manuscript_v1/tables' if os.path.isdir(f'{PRIVATE_ROOT}/manuscript_v1/tables') else f'{PKG}/manuscript/tables'
    ref_fig = f'{PRIVATE_ROOT}/manuscript_v1/figures' if os.path.isdir(f'{PRIVATE_ROOT}/manuscript_v1/figures') else f'{PKG}/manuscript/figures'
    T2 = compare_tables(f'{SB}/manuscript_regenerated/tables', ref_tab, tabs); print(T2.to_string(index=False))
    F2 = compare_pngs(f'{SB}/manuscript_regenerated/figures', ref_fig, sorted(os.path.basename(p) for p in glob.glob(f'{SB}/manuscript_regenerated/figures/*.png'))); print(F2.to_string(index=False))
    T2.to_csv(f'{WORK}/private_table_comparison.csv', index=False); F2.to_csv(f'{WORK}/private_figure_comparison.csv', index=False)
    STATUS['private_rerun_files'] = CMP.status.value_counts().to_dict(); STATUS['private_z3_labels_identical'] = z3_same
    STATUS['private_decisions_identical'] = dec_same; STATUS['private_tables'] = T2.status.value_counts().to_dict(); STATUS['private_figures'] = F2.status.value_counts().to_dict()
    KNOWN_TAB, KNOWN_FIG = {'TableS1_SYNTHETIC_homogenization_dose.csv'}, {'FigS1_SYNTHETIC_homogenization_dose.png'}   # CI bands depend on PYTHONHASHSEED (see repro_pipeline.HASHSEED_CI_FILES)
    assert CMP.status.isin(['IDENTICAL', 'POINT_IDENTICAL_CI_HASHSEED']).all() and z3_same and all(dec_same.values())
    assert (T2[~T2.file.isin(KNOWN_TAB)].status == 'IDENTICAL').all() and F2[~F2.file.isin(KNOWN_FIG)].status.isin(['PIXEL_IDENTICAL', 'NEAR_IDENTICAL']).all()
    print('PRIVATE RE-COMPUTATION REPRODUCED THE STORED Z1-Z4 RESULTS')
else:
    print('skipped (MODE is not quick_private)')
''')
md(r'''
## 5. Full re-run (`full`, requires `CONFIRM_FULL=True`) — **not executed in the packaging tests**

The steps call the original v2/H4 scripts (portable copies) in a separate sandbox `WORK/full_root`. Expected deviations:
- Model checkpoints were never saved, so models are retrained.
- The GPU runtime used for MotionAGFormer feature extraction was not recorded.
- Gradient boosting and the MotionAGFormer head are seed- and hardware-sensitive (the study already reports seed spread).

Results should agree with the paper within these limits, not bit-for-bit. If no GPU is available, the archived MotionAGFormer features from `PRIVATE_ROOT` are used. If they are not available either, the MotionAGFormer-dependent steps (magf heads, Z3) cannot run; the cell stops and says so.
''')
code(r'''
FULL = f'{WORK}/full_root'
if MODE == 'full' and CONFIRM_FULL:
    setup_sandbox(PKG, FULL)                       # portable code + frozen plans, no private inputs
    V2 = f'{FULL}/src/v2'
    envF = dict(CAREPD_ROOT=FULL, V2_ROOT=FULL, V2_RAW=RAW, V2_OUT=f'{FULL}/results/validated_v2', V2_SRC=V2)
    os.makedirs(envF['V2_OUT'], exist_ok=True)
    LOGF = f'{WORK}/full_run.log'
    if PRIVATE_ROOT and os.path.exists(f'{PRIVATE_ROOT}/data/features_labeled.parquet'):   # reference copy for the determinism check in features_v2
        shutil.copy(f'{PRIVATE_ROOT}/data/features_labeled.parquet', f'{FULL}/data/features_labeled.parquet')
    for s in ['audit_v2.py', 'audit_checks.py', 'features_v2.py']: run([sys.executable, s], V2, envF, LOGF)
    newf = f'{FULL}/results/validated_v2/features_labeled_v2.parquet'; envF['V2_FEATURES'] = newf
    if not os.path.exists(f'{FULL}/data/features_labeled.parquet'): shutil.copy(newf, f'{FULL}/data/features_labeled.parquet')
    run([sys.executable, 'session_verify_v2.py'], V2, envF, LOGF)
    t0 = time.time(); run([sys.executable, 'baselines_v2.py'], V2, envF, LOGF); print('baselines done', round(time.time() - t0), 's')
    STATUS['full_baselines'] = 'run'
else:
    print('skipped')
''')
code(r'''
if MODE == 'full' and CONFIRM_FULL:
    import torch
    from repro_pipeline import CAREPD_URL, CAREPD_COMMIT
    CP = f'{WORK}/CARE-PD'; clone(CAREPD_URL, CAREPD_COMMIT, CP); SHEN = f'{WORK}/shen_codabench'; clone(SHEN_URL, SHEN_COMMIT, SHEN)
    # the extractor scripts expect these fixed locations
    for src, dst in [(CP, '/content/CARE-PD'), (SHEN, '/content/shen_codabench')]:
        if not os.path.exists(dst): os.symlink(src, dst)
    A = '/content/shen_codabench/mocha/assets'
    subprocess.run(f'cd /content/CARE-PD/assets && ( [ -d Pretrained_checkpoints ] || (gdown -q 1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp && unzip -q -o Pretrained_checkpoints.zip) )', shell=True, check=True)
    shutil.copy('/content/CARE-PD/data/preprocessing/common/J_regressor_h36m_correct.npy', A)
    shutil.copy('/content/CARE-PD/assets/Pretrained_checkpoints/motionagformer/motionagformer-s-h36m.pth.tr', A)
    subprocess.run(f'{sys.executable} {A}/extract_smpl_npz.py --pkl /content/CARE-PD/data/preprocessing/common/body_models/smpl/SMPL_NEUTRAL.pkl --out {A}/smpl_neutral_clean.npz', shell=True, check=True)
    import hashlib
    md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
    print('checkpoint md5', md5(f'{A}/motionagformer-s-h36m.pth.tr'), '(study: 2c0d06b6a60610f080661c46c6f5f231)')
    envF['V2_CANON'] = f'{RAW}/Canonicalized_SMPL_pickles'
    if torch.cuda.is_available():
        envF['V2_MAGF_LIMIT'] = '0'; run([sys.executable, 'magf_extract_check.py'], V2, envF, LOGF)
        z = np.load(f'{FULL}/results/validated_v2/magf_reextract_limit0.npz', allow_pickle=True)
        np.savez_compressed(f'{FULL}/data/magf_jm.npz', X=z['X_side_glob'].astype(np.float32).mean(1).astype(np.float16), cohort=z['cohort'].astype(str),
                            subject=z['subject'].astype(str), walk=z['walk'].astype(str), y=z['y'])
        STATUS['full_magf_features'] = 're-extracted on GPU'
    elif PRIVATE_ROOT and os.path.exists(f'{PRIVATE_ROOT}/data/magf_jm.npz'):
        shutil.copy(f'{PRIVATE_ROOT}/data/magf_jm.npz', f'{FULL}/data/magf_jm.npz')
        envF['V2_MAGF_LIMIT'] = '3'; run([sys.executable, 'magf_extract_check.py'], V2, envF, LOGF)   # CPU subset check vs archived features
        STATUS['full_magf_features'] = 'archived features (no GPU); subset re-extraction check only'
    else:
        raise SystemExit('No GPU and no archived MotionAGFormer features: magf heads, H4 (magf_LR) and Z3 cannot be reproduced.')
    envF['V2_MAGF'] = f'{FULL}/data/magf_jm.npz'
    run([sys.executable, 'magf_v2.py'], V2, envF, LOGF)
    for s in ['agg_v2.py', 'summary_v2.py']: run([sys.executable, s], V2, envF, LOGF)
    H4 = f'{FULL}/src/h4'
    run([sys.executable, 'h4_base.py'], H4, envF, LOGF)
    for m in ['speed_LR', 'bio_HGB', 'magf_LR']: run([sys.executable, 'h4_agg.py'], H4, dict(envF, H4_MODELS=m, H4_TAG=m), LOGF)
    for s in ['h4_stats.py', 'h4_summary.py']: run([sys.executable, s], H4, envF, LOGF)
    STATUS['full_models'] = 'run'
''')
code(r'''
if MODE == 'full' and CONFIRM_FULL:
    SHEN = f'{WORK}/shen_codabench'
    t = run_z_pipeline(FULL, f'{SHEN}/mocha/code', LOGF); print('Z runtimes', t)
    run([sys.executable, 'make_figs.py'], f'{FULL}/code_fig', dict(CAREPD_ROOT=FULL, MV1_OUT=f'{FULL}/manuscript_regenerated'), LOGF)
    # results from re-trained models are compared with the published values; deviations are expected (see section 5 text)
    shutil.copytree(f'{FULL}/results', f'{WORK}/full_results_for_checks', ignore=shutil.ignore_patterns('*.npz', 'oof'))
    chkF = run_checks(f'{WORK}/full_results_for_checks', f'{WORK}/full_manuscript_value_checks.csv')
    print(chkF.status.value_counts().to_string()); print(chkF.assign(d=chkF.abs_diff).sort_values('d', ascending=False).head(25).to_string())
    STATUS['full_value_checks_vs_paper'] = chkF.status.value_counts().to_dict()
''')
md('## 6. Summary report')
code(r'''
rep = [f'# Reproduction report ({time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())})', f'MODE: {MODE}', f'PKG: {PKG}', f'python {sys.version.split()[0]}', '']
rep += [f'- **{k}**: {v}' for k, v in STATUS.items()]
open(f'{WORK}/REPRO_REPORT.md', 'w').write('\n'.join(rep) + '\n'); print('\n'.join(rep))
''')
nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'language_info': {'name': 'python'},
                  'colab': {'provenance': [], 'name': 'CARE_PD_Reproduce.ipynb'}}
nbf.write(nb, sys.argv[1])
print('notebook cells', len(C))
