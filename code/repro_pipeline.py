"""repro_pipeline.py -- helpers used by CARE_PD_Reproduce.ipynb for the private and full modes.

All work happens in a SANDBOX folder that has the same layout as the original project folder
(src/, data/, results/...). The analysis scripts are the path-portable copies in code/portable/
(see code/PATCHES.md: the only change is that the hard-coded project root became the environment
variable CAREPD_ROOT). Nothing is ever written to the original project folder or to the package.
"""
import os, sys, shutil, subprocess, hashlib, glob, time, json
import numpy as np, pandas as pd

Z_SCRIPTS = [  # (results sub-folder, script, plan file or None)
    ('Z1_confounder_analysis', 'z1_analysis.py', 'Z1_analysis_plan.md'),
    ('Z1_confounder_analysis', 'z1_posthoc_exploratory.py', None),
    ('Z2_ceiling_analysis', 'z2_analysis.py', 'Z2_analysis_plan.md'),
    ('Z3_replication', 'z3_replication.py', 'Z3_replication_plan.md'),
]
SHEN_URL, SHEN_COMMIT = 'https://github.com/jlshen025/codabench.git', 'a3c7ad5d226e09e9151d7ba59ce765e37315a91a'
CAREPD_URL, CAREPD_COMMIT = 'https://github.com/TaatiTeam/CARE-PD.git', '9bc22b0258b15369cd8b62f2de20c70b3754349f'

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def verify_sums(pkg):
    """Check SHA256SUMS.txt of the public package. Returns DataFrame(path, status)."""
    rows = []
    for line in open(f'{pkg}/SHA256SUMS.txt'):
        if not line.strip(): continue
        h, p = line.rstrip('\n').split('  ', 1)
        fp = f'{pkg}/{p}'
        rows.append(dict(path=p, status='OK' if os.path.exists(fp) and sha256(fp) == h else ('MISSING' if not os.path.exists(fp) else 'MISMATCH')))
    return pd.DataFrame(rows)

def setup_sandbox(pkg, sandbox, oof_dir=None, features=None, magf=None):
    """Create SANDBOX with portable code, frozen analysis plans and (optionally) the private inputs."""
    assert not os.path.exists(sandbox), f'{sandbox} exists; choose a new folder'
    os.makedirs(sandbox)
    shutil.copytree(f'{pkg}/code/portable/src', f'{sandbox}/src')
    for sub, script, plan in Z_SCRIPTS:
        os.makedirs(f'{sandbox}/results/{sub}', exist_ok=True)
        shutil.copy(f'{pkg}/code/portable/analysis/{sub}/{script}', f'{sandbox}/results/{sub}/{script}')
        if plan:
            shutil.copy(f'{pkg}/analysis_plans/{sub}/{plan}', f'{sandbox}/results/{sub}/{plan}')
            shutil.copy(f'{pkg}/analysis_plans/{sub}/PLAN_FREEZE.txt', f'{sandbox}/results/{sub}/PLAN_FREEZE.txt')
    os.makedirs(f'{sandbox}/code_z4'); shutil.copy(f'{pkg}/code/portable/analysis/Z4_synthesis/z4_unified.py', f'{sandbox}/code_z4/z4_unified.py')
    os.makedirs(f'{sandbox}/code_fig'); shutil.copy(f'{pkg}/code/portable/manuscript/make_figs.py', f'{sandbox}/code_fig/make_figs.py')
    os.makedirs(f'{sandbox}/data', exist_ok=True)
    if oof_dir: shutil.copytree(oof_dir, f'{sandbox}/results/validated_v2/oof')
    if features: shutil.copy(features, f'{sandbox}/data/features_labeled.parquet')
    if magf: shutil.copy(magf, f'{sandbox}/data/magf_jm.npz')
    return sandbox

def clone(url, commit, dest):
    if not os.path.exists(dest):
        subprocess.run(['git', 'clone', '-q', url, dest], check=True)
    subprocess.run(['git', '-C', dest, 'checkout', '-q', commit], check=True)
    head = subprocess.run(['git', '-C', dest, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    assert head == commit, (head, commit)
    return head

def run(cmd, cwd, env_extra, log):
    env = dict(os.environ); env.update({k: str(v) for k, v in env_extra.items()})
    for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: env.setdefault(k, '1')
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, shell=isinstance(cmd, str))
    with open(log, 'a') as f:
        f.write(f'\n===== {cmd} (cwd={cwd}) rc={p.returncode} {time.time()-t0:.0f}s\n{p.stdout[-20000:]}\nSTDERR:\n{p.stderr[-20000:]}\n')
    if p.returncode != 0:
        raise RuntimeError(f'{cmd} failed (rc={p.returncode}); see {log}\n{p.stderr[-3000:]}')
    return time.time() - t0

def run_z_pipeline(sandbox, shen_code, log, steps=('Z1', 'Z1post', 'Z2', 'Z3', 'Z4')):
    """Run Z1 -> Z4 exactly as in the study (same seeds and bootstrap sizes), inside SANDBOX."""
    env = dict(CAREPD_ROOT=sandbox, V2_ROOT=sandbox, Z1_ROOT=sandbox, Z2_ROOT=sandbox, Z3_ROOT=sandbox, Z4_ROOT=sandbox, SHEN_CODE=shen_code)
    times = {}
    plan = {'Z1': ('Z1_confounder_analysis', 'z1_analysis.py'), 'Z1post': ('Z1_confounder_analysis', 'z1_posthoc_exploratory.py'),
            'Z2': ('Z2_ceiling_analysis', 'z2_analysis.py'), 'Z3': ('Z3_replication', 'z3_replication.py')}
    for s in steps:
        if s == 'Z4':
            times[s] = run([sys.executable, 'z4_unified.py'], f'{sandbox}/code_z4', env, log)
        else:
            sub, script = plan[s]
            times[s] = run([sys.executable, script], f'{sandbox}/results/{sub}', env, log)
    return times

# Z2 synthetic illustration: z2_analysis.py builds the bootstrap frame from list(set(...)), whose order depends on
# Python's per-process hash seed (PYTHONHASHSEED). Point estimates are therefore exactly reproducible, but the
# bootstrap intervals (columns *_lo/*_hi) of this one file vary slightly between runs (observed max 0.008).
HASHSEED_CI_FILES = {'Z2_ceiling_analysis/synthetic_homogenization_dose.csv'}

def compare_csv_dirs(new_root, ref_root, rel_files, atol=1e-9):
    rows = []
    for rel in rel_files:
        a, b = f'{new_root}/{rel}', f'{ref_root}/{rel}'
        if not os.path.exists(a): rows.append(dict(file=rel, status='NOT_PRODUCED')); continue
        if not os.path.exists(b): rows.append(dict(file=rel, status='NO_REFERENCE')); continue
        A, B = pd.read_csv(a), pd.read_csv(b)
        if A.shape != B.shape or list(A.columns) != list(B.columns):
            rows.append(dict(file=rel, status='DIFFERENT_SHAPE', detail=f'{A.shape} vs {B.shape}')); continue
        maxd, same_txt = 0.0, True
        for c in A.columns:
            if A[c].dtype.kind in 'fiub' and B[c].dtype.kind in 'fiub':
                x, y = A[c].values.astype(float), B[c].values.astype(float)
                nn = ~(np.isnan(x) & np.isnan(y))
                if (np.isnan(x) != np.isnan(y)).any(): maxd = np.inf
                elif nn.any(): maxd = max(maxd, float(np.nanmax(np.abs(x[nn] - y[nn]))))
            else:
                same_txt &= bool((A[c].astype(str).values == B[c].astype(str).values).all())
        st = 'IDENTICAL' if (maxd <= atol and same_txt) else ('NUMERIC_DIFF' if same_txt else 'TEXT_DIFF')
        if st == 'NUMERIC_DIFF' and rel in HASHSEED_CI_FILES:
            pt = [c for c in A.columns if A[c].dtype.kind == 'f' and not c.endswith(('_lo', '_hi'))]
            pmax = float(np.nanmax(np.abs(A[pt].values - B[pt].values)))
            if pmax <= atol: st = 'POINT_IDENTICAL_CI_HASHSEED'
        rows.append(dict(file=rel, status=st, detail=f'max abs diff {maxd:.3g}'))
    return pd.DataFrame(rows)

Z_OUTPUT_FILES = [
    'Z1_confounder_analysis/primary_results.csv', 'Z1_confounder_analysis/within_cohort.csv', 'Z1_confounder_analysis/sensitivity.csv',
    'Z1_confounder_analysis/descriptives.csv', 'Z1_confounder_analysis/participant_deltas_SUBJ5.csv', 'Z1_confounder_analysis/participant_deltas_LOCO.csv',
    'Z1_confounder_analysis/posthoc_exploratory.csv',
    'Z2_ceiling_analysis/observed_decomposition.csv', 'Z2_ceiling_analysis/observed_by_cohort.csv', 'Z2_ceiling_analysis/observed_by_model.csv',
    'Z2_ceiling_analysis/observed_homogeneous_reference.csv', 'Z2_ceiling_analysis/synthetic_homogenization_dose.csv',
    'Z2_ceiling_analysis/observed_participant_terms_SUBJ5.csv', 'Z2_ceiling_analysis/observed_participant_terms_LOCO.csv',
    'Z3_replication/summary_metrics.csv', 'Z3_replication/per_seed_metrics.csv', 'Z3_replication/contrasts_bootstrap.csv',
    'Z3_replication/within_participant_summary.csv', 'Z3_replication/within_participant_bootstrap.csv',
    'Z4_synthesis/z4_unified_inference.csv']
