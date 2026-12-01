"""Stage 2: documentation, requirements, sha256 manifest with shareability flags, shareable ZIP.
Copy-only; originals outside Reproducibility_Backup are hash-checked before/after."""
import os, sys, hashlib, shutil, zipfile, json, re, io
import numpy as np, pandas as pd

R = '/content/drive/MyDrive/CARE_PD_Q1'; BK = R + '/Reproducibility_Backup'
Z = R + '/CARE_PD_Reproducibility.zip'
assert os.path.isdir(BK) and not os.path.exists(Z)
STAGE = '/content/_repro_stage'  # docs + archiving scripts delivered here

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def files_under(root, skip=()):
    out = []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in skip and d != '__pycache__']
        out += [os.path.join(dp, f) for f in fn if not f.endswith('.pyc')]
    return sorted(out)

orig = files_under(R, skip=('Reproducibility_Backup',))
before = {p: sha(p) for p in orig}

# docs + archiving scripts
for f in ['README_REPRODUCE.md', 'missing_artifacts.md']:
    shutil.copy(f'{STAGE}/{f}', f'{BK}/{f}')
os.makedirs(BK + '/01_code/archiving', exist_ok=True)
for f in ['build_backup.py', 'finalize_backup.py']:
    shutil.copy(f'{STAGE}/{f}', f'{BK}/01_code/archiving/{f}')
shutil.copy('/content/_build_backup.log', BK + '/05_logs/archiving_stage1_log.txt')

# requirements.txt (pinned from the actual CPU runtime)
freeze = open(BK + '/04_environment/pip_freeze_cpu_runtime.txt').read().splitlines()
want = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'pyarrow', 'torch', 'huggingface-hub', 'huggingface_hub', 'gdown',
        'smplx', 'nbformat', 'nbconvert', 'matplotlib', 'joblib', 'threadpoolctl', 'chumpy']
req = []
for line in freeze:
    name = re.split(r'[=@ <>]', line)[0].strip().lower().replace('_', '-')
    if name in [w.lower().replace('_', '-') for w in want] and '==' in line:
        req.append(line.strip())
hdr = ['# Pinned from the Colab CPU runtime that ran the experiments (pip freeze captured 2026-10-14, Python 3.13).',
       '# The GPU runtime used for MotionAGFormer feature extraction was not recorded (see missing_artifacts.md, A2).',
       '# Full list: 04_environment/pip_freeze_cpu_runtime.txt']
missing_req = sorted(set(w for w in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'pyarrow', 'torch', 'huggingface-hub', 'gdown', 'smplx', 'nbformat', 'matplotlib'])
                     - set(re.split('==', r)[0].lower().replace('_', '-') for r in req))
if missing_req: hdr.append('# Not found in pip freeze of this runtime (install separately if needed): ' + ', '.join(missing_req))
open(BK + '/requirements.txt', 'w').write('\n'.join(hdr + sorted(req)) + '\n')

# shareability rules
LABEL_COLS = {'y', 'updrs', 'label', 'labels', 'updrs_gait', 'mixed', 'modal', 'm', 'mf', 'k', 'y_true', 'gt'}
ID_COLS = {'uid', 'walk', 'subject', 'participant', 'unnamed: 0'}
def share_decision(rel, p):
    top = rel.split('/')[0]
    if top.startswith('07_PRIVATE') or top.startswith('08_PRIVATE'): return 'no', 'private folder (licensed/derived data or third-party asset)'
    ext = os.path.splitext(p)[1].lower()
    if ext in ('.parquet', '.pkl', '.pth', '.tr', '.bin', '.pt'): return 'no', 'data/model binary not redistributable'
    if ext == '.csv':
        try: df = pd.read_csv(p, nrows=50)
        except Exception as e: return 'no', f'unreadable csv ({e})'
        cols = {c.lower() for c in df.columns}
        has_id = bool(cols & ID_COLS) or (len(df.columns) and df.iloc[:, 0].astype(str).str.contains('/').any())
        lab = cols & LABEL_COLS
        if has_id and lab: return 'no', f'per-walk/participant rows with label-derived columns {sorted(lab)}'
        return 'yes', ''
    if ext == '.npz':
        try: keys = set(np.load(p, allow_pickle=True).files)
        except Exception as e: return 'no', f'unreadable npz ({e})'
        if keys & {'y', 'uid', 'labels', 'subject', 'walk'}: return 'no', f'npz contains labels/identifiers {sorted(keys & {"y","uid","labels","subject","walk"})}'
        return 'yes', ''
    if ext == '.json':
        t = open(p).read()
        if re.search(r'"(y|updrs)"\s*:\s*\[', t): return 'no', 'json with label arrays'
        return 'yes', ''
    return 'yes', ''

rows = []
for p in files_under(BK):
    rel = os.path.relpath(p, BK)
    if rel == 'manifest_sha256.csv': continue
    s, why = share_decision(rel, p)
    rows.append(dict(path=rel, bytes=os.path.getsize(p), sha256=sha(p), in_shareable_zip=s, exclusion_reason=why))
man = pd.DataFrame(rows)
man.to_csv(BK + '/manifest_sha256.csv', index=False)

# secret scan on everything going into the ZIP
pat = re.compile(r'(hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_-]{30,}|sk-[A-Za-z0-9]{30,})')
hits = []
for r in man[man.in_shareable_zip == 'yes'].itertuples():
    if os.path.splitext(r.path)[1].lower() in ('.py', '.md', '.txt', '.ipynb', '.json', '.csv', '.log'):
        if pat.search(open(f'{BK}/{r.path}', errors='ignore').read()): hits.append(r.path)
assert not hits, f'possible secrets in {hits}'

tmp = '/content/_repro.zip'
if os.path.exists(tmp): os.remove(tmp)
inc = man[man.in_shareable_zip == 'yes']
with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zf:
    for r in inc.itertuples(): zf.write(f'{BK}/{r.path}', 'CARE_PD_Reproducibility/' + r.path)
    zf.write(BK + '/manifest_sha256.csv', 'CARE_PD_Reproducibility/manifest_sha256.csv')
    zf.writestr('CARE_PD_Reproducibility/ZIP_CONTENTS_NOTE.txt',
                'Shareable subset of CARE_PD_Q1/Reproducibility_Backup. Excluded files (licensed raw/derived data, label tables, third-party binaries) are listed in manifest_sha256.csv with in_shareable_zip=no. Raw CARE-PD data must be obtained from the official source (see README_REPRODUCE.md).\n')
shutil.copy(tmp, Z)
zz = zipfile.ZipFile(Z); bad = zz.testzip()
names = zz.namelist()
assert not any(n.endswith('.parquet') or 'PRIVATE' in n for n in names)
after = {p: sha(p) for p in orig}
assert before == after, 'original files changed!'
print(json.dumps(dict(backup_files=len(man), shareable=int((man.in_shareable_zip == 'yes').sum()), excluded=int((man.in_shareable_zip == 'no').sum()),
                      zip_entries=len(names), zip_bytes=os.path.getsize(Z), testzip=bad, zip_sha256=sha(Z),
                      backup_bytes=int(man.bytes.sum()), originals_unchanged=before == after, requirements=req, missing_req=missing_req), indent=1))
print(man[man.in_shareable_zip == 'no'].groupby('exclusion_reason').size().to_string())
