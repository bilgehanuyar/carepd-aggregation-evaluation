"""MAGF feature re-extraction check: runs Shen 2026's public extractor (frozen MotionAGFormer-S, official CARE-PD
checkpoint) on the first N walks per cohort in a fresh environment and compares joint-mean features with the cached
data/magf_jm.npz (float16). Full re-extraction: set V2_MAGF_LIMIT=0 (GPU strongly recommended, ~5 min on T4)."""
import sys, os, subprocess, hashlib; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from common_v2 import *
LIMIT=int(os.environ.get('V2_MAGF_LIMIT','3')); LIB='/content/shen_codabench/mocha/training/lib'
CANON=os.environ.get('V2_CANON','/content/CARE_PD_Q1/data/raw/Canonicalized_SMPL_pickles')
A='/content/shen_codabench/mocha/assets'
for f,md5 in [('motionagformer-s-h36m.pth.tr','2c0d06b6a60610f080661c46c6f5f231'),('J_regressor_h36m_correct.npy','57176924f79106f64dcafd64d4a1df6d')]:
    h=hashlib.md5(open(f'{A}/{f}','rb').read()).hexdigest(); print(f, h, 'OK' if h==md5 else 'MD5 MISMATCH')
out=f'{OUT}/magf_reextract_limit{LIMIT}.npz'
cmd=f'cd {LIB} && CAREPD_DIR={CANON} python extract_feats.py --views side_glob --min_frames 15 --out {out}'+(f' --limit {LIMIT}' if LIMIT else '')
print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout[-800:])
z=np.load(out, allow_pickle=True); X=z['X_side_glob'].astype(np.float32).mean(1)
c=np.load(f'{ROOT}/data/magf_jm.npz', allow_pickle=True); key={f'{s}/{w}':i for i,(s,w) in enumerate(zip(c['subject'],c['walk']))}
ix=[key[f'{s}/{w}'] for s,w in zip(z['subject'],z['walk'])]; C=c['X'][ix].astype(np.float32)
rel=np.abs(X-C).max()/np.abs(C).max(); cos=(X*C).sum(1)/np.linalg.norm(X,axis=1)/np.linalg.norm(C,axis=1)
print('re-extracted walks', len(ix), 'max |diff| relative', float(rel), 'min cosine', float(cos.min()), 'labels equal', bool((z['y']==c['y'][ix]).all()))
