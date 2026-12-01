"""build_repro_v2.py -- builds CARE_PD_Q1/Reproducibility_v2 (copy-only; never modifies project files).
Stage 1 (this script, --stage build): snapshot hashes, copy code/plans/aggregate results, portable code + patches,
private folder + manifest. Stage 2 (--stage finalize): checksums, audit, public ZIP, post-build integrity check."""
import os, sys, re, glob, json, shutil, hashlib, difflib, py_compile, zipfile, subprocess, platform, time
import numpy as np, pandas as pd

R = '/content/drive/MyDrive/CARE_PD_Q1'
OLD = R + '/Reproducibility_Backup'
NEW = R + '/Reproducibility_v2'
PUB = NEW + '/CARE_PD_Reproducibility_v2_public'
PRIV = NEW + '/PRIVATE_DO_NOT_SHARE'
LOGF = NEW + '/build_log.txt'
SNAP_DIRS = ['src', 'notebooks', 'configs', 'results', 'manuscript_v1', 'reports', 'data']

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def log(*a):
    s = ' '.join(str(x) for x in a); print(s)
    with open(LOGF, 'a') as f: f.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + s + '\n')

COPIES = []
def cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    h0 = sha256(src); shutil.copy2(src, dst); h1 = sha256(dst); h2 = sha256(src)
    assert h0 == h1 == h2, src
    COPIES.append(dict(source=os.path.relpath(src, R), dest=os.path.relpath(dst, NEW), sha256=h0, bytes=os.path.getsize(dst)))

def snapshot(out_csv):
    rows = []
    for d in SNAP_DIRS:
        for p in glob.glob(f'{R}/{d}/**/*', recursive=True):
            if os.path.isfile(p) and '__pycache__' not in p:
                rows.append(dict(path=os.path.relpath(p, R), bytes=os.path.getsize(p), sha256=sha256(p)))
    for p in glob.glob(f'{R}/*.zip') + glob.glob(f'{OLD}/*.*'):
        rows.append(dict(path=os.path.relpath(p, R), bytes=os.path.getsize(p), sha256=sha256(p)))
    pd.DataFrame(rows).to_csv(out_csv, index=False); return len(rows)

ROOT_RE = re.compile(r"(?<![fFrRbBuU])(['\"])/content/drive/MyDrive/CARE_PD_Q1")
def make_portable(src, dst, diffs):
    s = open(src).read()
    n = len(ROOT_RE.findall(s))
    t = ROOT_RE.sub(lambda m: "__import__('os').environ['CAREPD_ROOT']+" + m.group(1), s)
    left = t.count('/content/drive/MyDrive/CARE_PD_Q1')
    os.makedirs(os.path.dirname(dst), exist_ok=True); open(dst, 'w').write(t)
    py_compile.compile(dst, cfile='/tmp/_portable_check.pyc', doraise=True)
    if n or left:
        diffs.append((os.path.relpath(dst, PUB), n, left, ''.join(difflib.unified_diff(s.splitlines(True), t.splitlines(True), 'original/' + os.path.basename(src), 'portable/' + os.path.basename(dst), n=0))))

def mask_small(df, ncol, k=5):
    df = df.copy(); small = df[ncol].astype(float) < k
    keep = {ncol, 'protocol', 'cohort', 'mixed', 'group', 'sample', 'cohorts', 'model', 'n_walks', 'walks_total', 'walks_median', 'n_participants', 'n'}
    for c in df.columns:
        if c not in keep and df[c].dtype.kind == 'f': df.loc[small, c] = np.nan
    df['suppressed_small_cell_lt5'] = small.values
    return df

def stage_build():
    assert not os.path.exists(NEW), 'Reproducibility_v2 already exists'
    os.makedirs(NEW); os.makedirs(PUB); os.makedirs(PRIV); os.makedirs(NEW + '/integrity')
    log('build start; python', sys.version.split()[0])
    log('pre-build snapshot files:', snapshot(NEW + '/integrity/pre_build_sha256.csv'))
    # ---- 1. original code ----
    code_map = {}
    for p in sorted(glob.glob(f'{R}/src/*.py')): code_map[p] = f'code/original/src/{os.path.basename(p)}'
    for sub in ['v2', 'h4']:
        for p in sorted(glob.glob(f'{R}/src/{sub}/*.py')): code_map[p] = f'code/original/src/{sub}/{os.path.basename(p)}'
    analysis = [('Z1_confounder_analysis', 'z1_analysis.py'), ('Z1_confounder_analysis', 'z1_posthoc_exploratory.py'),
                ('Z2_ceiling_analysis', 'z2_analysis.py'), ('Z3_replication', 'z3_replication.py'), ('Z4_synthesis', 'z4_unified.py')]
    for sub, s in analysis: code_map[f'{R}/results/{sub}/{s}'] = f'code/original/analysis/{sub}/{s}'
    code_map[f'{R}/manuscript_v1/code/make_figs.py'] = 'code/original/manuscript/make_figs.py'
    for p in sorted(glob.glob(f'{OLD}/01_code/archiving/*.py')): code_map[p] = f'code/original/archiving_v1/{os.path.basename(p)}'
    for p in sorted(glob.glob(f'{R}/notebooks/*.ipynb')): code_map[p] = f'code/original/notebooks/{os.path.basename(p)}'
    for src, rel in code_map.items(): cp(src, f'{PUB}/{rel}')
    # ---- 2. portable code ----
    diffs = []
    for src, rel in code_map.items():
        if rel.endswith('.py') and '/archiving_v1/' not in rel:
            make_portable(f'{PUB}/{rel}', f'{PUB}/' + rel.replace('code/original/', 'code/portable/'), diffs)
    with open(f'{PUB}/code/PATCHES.md', 'w') as f:
        f.write('# Path patches: code/original -> code/portable\n\n')
        f.write('The ONLY change is mechanical: every string literal starting with the hard-coded project root\n')
        f.write("`'/content/drive/MyDrive/CARE_PD_Q1` became `__import__('os').environ['CAREPD_ROOT']+'`.\n")
        f.write('Consequence: portable scripts refuse to run unless CAREPD_ROOT is set, so they can never write into the\n')
        f.write('original project folder by accident. All other lines are byte-identical (diffs below, generated automatically).\n')
        f.write('Files without a hard-coded root are identical copies. Every portable file was byte-compiled (py_compile) successfully.\n\n')
        for rel, n, left, d in diffs:
            f.write(f'## {rel}\nreplacements: {n}; remaining hard-coded occurrences (f-strings etc., must be 0): {left}\n\n```diff\n{d}```\n\n')
    bad = [d for d in diffs if d[2] != 0]
    log('portable files patched:', len(diffs), 'with leftovers:', [b[0] for b in bad])
    assert not bad
    # ---- 3. plans, configs, provenance ----
    for sub, plan in [('Z1_confounder_analysis', 'Z1_analysis_plan.md'), ('Z2_ceiling_analysis', 'Z2_analysis_plan.md'), ('Z3_replication', 'Z3_replication_plan.md')]:
        cp(f'{R}/results/{sub}/{plan}', f'{PUB}/analysis_plans/{sub}/{plan}')
        cp(f'{R}/results/{sub}/PLAN_FREEZE.txt', f'{PUB}/analysis_plans/{sub}/PLAN_FREEZE.txt')
    cp(f'{R}/results/h4_pilot/H4_protocol.md', f'{PUB}/analysis_plans/h4_pilot/H4_protocol.md')
    cp(f'{R}/configs/feature_sets.json', f'{PUB}/configs/feature_sets.json')
    for f in ['third_party_provenance.json', 'raw_data_sha256.csv', 'pip_freeze_cpu_runtime.txt', 'environment_info.json']:
        cp(f'{OLD}/04_environment/{f}', f'{PUB}/environment/study_runtime_2026-10-14/{f}')
    # ---- 4. aggregate results (whitelist) ----
    W = {'validated_v2': ['summary_v2.csv', 'experiment_results_v2.csv', 'experiment_results_v2_baselines.csv', 'experiment_results_v2_magf.csv',
                          'aggregation_summary_v2.csv', 'aggregation_paired_summary_v2.csv', 'aggregation_paired_v2.csv', 'aggregation_v2.csv',
                          'session_verification_v2.csv', 'audit_checks_v1.json'],
         'h4_pilot': ['absolute_scores.csv', 'absolute_scores_wide.csv', 'bootstrap_cells.csv', 'bootstrap_subgroups.csv', 'bootstrap_cohorts.csv',
                      'heterogeneity_auc.csv', 'selected_configs.csv', 'selected_configs_bio_HGB.csv', 'selected_configs_magf_LR.csv',
                      'selected_configs_speed_LR.csv', 'decision.json'],
         'Z1_confounder_analysis': ['primary_results.csv', 'within_cohort.csv', 'sensitivity.csv', 'posthoc_exploratory.csv', 'decision.json', 'run_log.txt'],
         'Z2_ceiling_analysis': ['observed_decomposition.csv', 'observed_by_cohort.csv', 'observed_by_model.csv', 'synthetic_homogenization_dose.csv',
                                 'decision.json', 'identity_check.txt', 'run_log.txt'],
         'Z3_replication': ['summary_metrics.csv', 'per_seed_metrics.csv', 'contrasts_bootstrap.csv', 'within_participant_summary.csv',
                            'within_participant_bootstrap.csv', 'fidelity_checks.json', 'decision.json', 'run_log.txt'],
         'Z4_synthesis': ['z4_unified_inference.csv', 'z4_summary.json', 'run_log.txt']}
    for sub, files in W.items():
        for f in files: cp(f'{R}/results/{sub}/{f}', f'{PUB}/results_aggregate/{sub}/{f}')
    masked = [('validated_v2', 'heterogeneity_summary_v2.csv', 'n_participants'), ('Z1_confounder_analysis', 'descriptives.csv', 'n_participants'),
              ('Z2_ceiling_analysis', 'observed_homogeneous_reference.csv', 'n')]
    for sub, f, ncol in masked:
        d = mask_small(pd.read_csv(f'{R}/results/{sub}/{f}'), ncol)
        out = f'{PUB}/results_aggregate/{sub}/' + f.replace('.csv', '_public_masked.csv'); d.to_csv(out, index=False)
        COPIES.append(dict(source=f'results/{sub}/{f}', dest=os.path.relpath(out, NEW), sha256=sha256(out), bytes=os.path.getsize(out), note='derived: cells with <5 participants masked'))
    # ---- 5. manuscript tables and public figures ----
    for p in sorted(glob.glob(f'{R}/manuscript_v1/tables/*.csv')): cp(p, f'{PUB}/manuscript/tables/{os.path.basename(p)}')
    for p in sorted(glob.glob(f'{R}/manuscript_v1/figures/*')):
        b = os.path.basename(p)
        cp(p, (f'{PRIV}/manuscript_figures/{b}' if b.startswith(('Fig1_', 'Fig2_')) else f'{PUB}/manuscript/figures/{b}'))
    for p in ['Z1_confounder_analysis/Z1_decision_report.md', 'Z2_ceiling_analysis/Z2_decision_report.md', 'Z3_replication/Z3_decision_report.md',
              'Z4_synthesis/Z4_final_report.md', 'h4_pilot/H4_report.md']:
        cp(f'{R}/results/{p}', f'{PUB}/docs/internal_reports_tr/{os.path.basename(p)}')
    # ---- 6. private copies (small files only) + manifest of required private inputs ----
    priv_small = ['Z1_confounder_analysis/participant_deltas_SUBJ5.csv', 'Z1_confounder_analysis/participant_deltas_LOCO.csv',
                  'Z1_confounder_analysis/descriptives.csv', 'Z2_ceiling_analysis/observed_participant_terms_SUBJ5.csv',
                  'Z2_ceiling_analysis/observed_participant_terms_LOCO.csv', 'Z2_ceiling_analysis/observed_homogeneous_reference.csv',
                  'Z3_replication/predicted_labels_PRIVATE.npz', 'validated_v2/heterogeneity_v2.csv', 'validated_v2/heterogeneity_summary_v2.csv',
                  'h4_pilot/fold_rows.csv', 'h4_pilot/fold_rows_bio_HGB.csv', 'h4_pilot/fold_rows_magf_LR.csv', 'h4_pilot/fold_rows_speed_LR.csv']
    for p in priv_small: cp(f'{R}/results/{p}', f'{PRIV}/results/{p}')
    need = []
    req = [('data/features_labeled.parquet', 'quick_private: Z3; full: comparison', 'biomechanical features + labels (derived from licensed data)'),
           ('data/magf_jm.npz', 'quick_private: Z3; full without GPU', 'MotionAGFormer-S joint-mean features + labels'),
           ('results/validated_v2/oof/index_v2.csv', 'quick_private: Z1-Z4', 'walk index with clinical labels')]
    req += [(os.path.relpath(p, R), 'quick_private: Z1-Z4', 'out-of-fold posteriors per walk') for p in sorted(glob.glob(f'{R}/results/validated_v2/oof/*.npz'))]
    req += [(os.path.relpath(p, R), 'H4 re-analysis', 'H4 per-walk predictions') for p in sorted(glob.glob(f'{R}/results/h4_pilot/agg/*.npz'))]
    for rel, used, what in req:
        p = f'{R}/{rel}'; old = glob.glob(f'{OLD}/**/{os.path.basename(rel)}', recursive=True)
        need.append(dict(file=rel, used_for=used, content=what, bytes=os.path.getsize(p), sha256=sha256(p),
                         project_location=f'MyDrive/CARE_PD_Q1/{rel}', also_in_old_backup='; '.join(os.path.relpath(o, R) for o in old[:2])))
    pd.DataFrame(need).to_csv(f'{PRIV}/PRIVATE_INPUTS_MANIFEST.csv', index=False)
    pd.DataFrame(COPIES).to_csv(NEW + '/integrity/copy_log.csv', index=False)
    log('build stage done: copies', len(COPIES), 'private inputs listed', len(need))

# ------------------------------------------------------------------ finalize
FORBID_EXT = {'.npz', '.npy', '.pkl', '.pickle', '.parquet', '.pth', '.pt', '.tr', '.h5', '.ckpt', '.feather', '.zip'}
ALLOW_EXT = {'.py', '.ipynb', '.md', '.txt', '.csv', '.json', '.png', '.pdf'}
FORBID_COLS = {'uid', 'subject', 'walk', 'walk_id', 'y', 'updrs', 'label', 'labels', 'y_true', 'y_pred', 'pred', 'P', 'prob', 'posterior', 'medication', 'unit_doc', 'unit_emp', 'sid'}
SECRET_RE = re.compile(r'(hf_[A-Za-z0-9]{25,}|AIza[0-9A-Za-z_\-]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|ya29\.[0-9A-Za-z_\-]{20,}|xox[bap]-[0-9A-Za-z\-]{10,})')
EMAIL_RE = re.compile(r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}')
ID_RE = re.compile(r'(\b\d{3}-\d{2}-\d{6}\b|\bSUB\d{2}\b|\bP0\d{2}\b|\bvid\d{4}\b|\bday\d{3}\b|_wid\d|3DGait/\d|BMCLab/SUB|T-SDU-PD/P0)')

def audit_file(path, rel):
    ext = os.path.splitext(path)[1].lower(); flags, warns = [], []
    if ext in FORBID_EXT: flags.append(f'forbidden extension {ext}')
    if ext not in ALLOW_EXT: flags.append(f'extension not on allow-list {ext}')
    txt = ''
    if ext in {'.py', '.ipynb', '.md', '.txt', '.csv', '.json'}:
        txt = open(path, errors='replace').read()
        if SECRET_RE.search(txt): flags.append('possible secret/token')
        em = sorted(set(EMAIL_RE.findall(txt)) - {'noreply@anthropic.com'})
        if em: warns.append('email-like strings: ' + ', '.join(em[:3]))
        ids = sorted(set(m.group(0) for m in ID_RE.finditer(txt)))
        if ids: (flags if ext == '.csv' else warns).append('dataset walk/participant ID patterns: ' + ', '.join(ids[:6]) + (' ...' if len(ids) > 6 else ''))
    if ext == '.json':
        keys = set(re.findall(r'"([A-Za-z_]+)"\s*:', txt))
        bad = sorted(keys & (FORBID_COLS | {'walks_named_trimmed', 'bmclab_session_key_mismatch'}))
        if bad: flags.append('per-walk/participant keys in JSON: ' + ', '.join(bad))
    if ext == '.ipynb':
        nb = json.loads(txt); outs = sum(len(c.get('outputs', [])) for c in nb.get('cells', []) if c.get('cell_type') == 'code')
        if outs: warns.append(f'notebook has {outs} stored outputs')
    if ext == '.csv':
        d = pd.read_csv(path)
        bad = sorted(set(d.columns) & FORBID_COLS)
        if bad: flags.append('per-walk/participant columns: ' + ', '.join(bad))
        if len(d) > 2000: warns.append(f'{len(d)} rows')
        for ncol in ['n_participants', 'n']:
            if ncol in d.columns and 'suppressed_small_cell_lt5' not in d.columns:
                sm = d[ncol].astype(float) < 5
                if sm.any() and d.loc[sm].select_dtypes('float').drop(columns=[ncol], errors='ignore').notna().any().any():
                    warns.append(f'{int(sm.sum())} rows with {ncol}<5 carrying metrics')
    return dict(path=rel, bytes=os.path.getsize(path), sha256=sha256(path), flags='; '.join(flags), warnings='; '.join(warns),
                verdict='BLOCK' if flags else ('REVIEWED_WARNING' if warns else 'OK'))

def stage_finalize():
    files = sorted(p for p in glob.glob(f'{PUB}/**/*', recursive=True) if os.path.isfile(p))
    files = [p for p in files if os.path.basename(p) not in ('SHA256SUMS.txt', 'PUBLIC_ARCHIVE_AUDIT.csv')]
    A = pd.DataFrame([audit_file(p, os.path.relpath(p, PUB)) for p in files])
    A.to_csv(f'{PUB}/PUBLIC_ARCHIVE_AUDIT.csv', index=False)
    log('audit:', A.verdict.value_counts().to_dict())
    if (A.verdict == 'BLOCK').any():
        print(A[A.verdict == 'BLOCK'].to_string()); raise SystemExit('BLOCKING audit findings; archive not built')
    with open(f'{PUB}/SHA256SUMS.txt', 'w') as f:
        for p in files + [f'{PUB}/PUBLIC_ARCHIVE_AUDIT.csv']: f.write(f'{sha256(p)}  {os.path.relpath(p, PUB)}\n')
    zp = NEW + '/CARE_PD_Reproducibility_v2_public.zip'
    assert not os.path.exists(zp)
    allf = sorted(p for p in glob.glob(f'{PUB}/**/*', recursive=True) if os.path.isfile(p))
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in allf: z.write(p, 'CARE_PD_Reproducibility_v2_public/' + os.path.relpath(p, PUB))
    with zipfile.ZipFile(zp) as z:
        names = z.namelist(); assert len(names) == len(allf)
        for n in names:
            assert hashlib.sha256(z.read(n)).hexdigest() == sha256(PUB + '/' + n.split('/', 1)[1]), n
            assert os.path.splitext(n)[1].lower() not in FORBID_EXT, n
    log('zip entries', len(names), 'zip sha256', sha256(zp), 'bytes', os.path.getsize(zp))
    # post-build integrity: nothing in the project changed
    pre = pd.read_csv(NEW + '/integrity/pre_build_sha256.csv'); changed = []
    for _, r in pre.iterrows():
        p = f'{R}/{r.path}'
        if not os.path.exists(p) or sha256(p) != r.sha256: changed.append(r.path)
    log('post-build: pre-existing files checked', len(pre), 'changed/missing', len(changed), changed[:5])
    json.dump(dict(zip=os.path.relpath(zp, R), zip_sha256=sha256(zp), zip_entries=len(names), audit=A.verdict.value_counts().to_dict(),
                   preexisting_files_checked=len(pre), preexisting_files_changed=changed), open(NEW + '/integrity/build_summary.json', 'w'), indent=2)

if __name__ == '__main__':
    {'build': stage_build, 'finalize': stage_finalize}[sys.argv[1]]()
