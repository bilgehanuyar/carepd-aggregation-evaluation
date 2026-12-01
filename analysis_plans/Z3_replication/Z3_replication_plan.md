# Z3 Replication Plan: MoCha 2026 #1 (Shen) Subject Aggregation + Subject-kNN under CARE-PD validated_v2 Protocols (FROZEN)

Status: frozen BEFORE any Z3 result was computed. The sha256 is in `results/Z3_replication/PLAN_FREEZE.txt`; the script refuses to run if this file changes.
Date: 2026-10-15.

## 0. Source of the method (official code, read before freezing)

- **Repository:** github.com/jlshen025/codabench, folder `mocha/`, commit a3c7ad5d226e09e9151d7ba59ce765e37315a91a (MIT). Paper: arXiv 2608.20587.
- **Deployed config** (`code/config.json`): `{"views":["side_glob"],"reduce":"jointmean","tta":["orig"],"tau":0.5,"subj_smooth":1.0,"center_lam":0.9,"nbr_smooth":0.4,"nbr_k":5}`.
  - Code defaults that apply: `center_unit="walk"`, `decode="op"`, `gate_thr=0`, `post_shrink=0`, no `vote_configs`, `_MIN_FOR_ADJUST=8`.
- **Pipeline in `run.py:predict()`:**
  1. z-score with the head's stored train statistics.
  2. Transductive centering: Xz ← Xz − 0.9·mean_test(Xz), walk-weighted.
  3. Linear head → softmax.
  4. Subject-mean posterior (λ = 1).
  5. `_pool_beyond_subject`: each subject is blended with its k = 5 nearest subjects (including itself). Similarity is cosine on the subject-mean of the centered z-scored embedding, with weight 0.4.
  6. `_logit_adjust_decide`: divide by the predicted class marginal^0.5, argmax. If fewer than 2 classes are predicted, or one class takes more than 85% of predictions, fall back to plain argmax.
- **Head recipe** (`training/train_final_head.py`):
  - Linear(512→4), FocalLoss(α=1, γ=1), AdamW lr 1e-3 wd 1e-3, batch 64, StepLR 0.99.
  - Epoch tuning: on a random 15% walk-level split, by 4-class macro-F1.
  - Refit: on 100% of labeled data. Training features are **augmented**: speed warp, jitter, frame dropout.

## 1. What is reproduced exactly, and what only approximately

| Component | Status in Z3 |
|---|---|
| Encoder, view, clip length, joint-mean reduction | **Same.** Features were extracted with Shen's `extract_feats.py` (side_glob, 81-frame clips, official checkpoint md5 2c0d06b6…), stored as `data/magf_jm.npz`. |
| TTA | **Same** (`orig` only). |
| Head architecture, loss, optimizer, scheduler, batch | **Same** (validated_v2 `magf_v2.py`). |
| Head training data | **APPROXIMATE.** Per outer fold, outer-train only, **without augmentation**. The augmented feature cache was not extracted (needs GPU). The shipped weights cannot be used: they were trained on all labeled participants, so using them would leak test participants. |
| Head epoch selection | **APPROXIMATE.** Participant-grouped 15% inner split with mF1_present, instead of a random walk-level split with 4-class macro-F1. Ours is the leak-free variant; Shen's random walk-level split lets the same participant appear in both parts. |
| z-score statistics | Outer-train statistics, analogous to the head's stored train statistics. |
| Centering c = 0.9, walk-weighted test mean | **Same.** validated_v2 `magf_focal_tc` used exactly this on each test fold. Checked in §4 (F2). |
| Subject mean, subject-kNN pooling, q-divisor op-point | **Same CODE.** The official functions `_pool_beyond_subject` and `_logit_adjust_decide` are imported from `run.py`, or copied verbatim and checked for identical output (F3). |
| "Test set" for the transductive steps | **DIFFERENT by construction.** Shen used the pooled hidden test (372 walks, unseen sites). Here each outer test fold is used: SUBJ5 folds of ~22 participants from mixed cohorts; the LOCO test fold is one cohort. |
| Hyperparameters (c, λ, k, λ_nbr, τ) | Fixed at the published values. Shen selected them on hidden-test server scores; we do **not** tune them. No Z3 parameter is selected on any label. |

The result is therefore labeled a **"protocol-faithful re-implementation with an approximate head."** It is not a bit-exact reproduction of the submitted entry, and it is not compared with the hidden-test score.

## 2. Compared methods (all use the same OOF posteriors; no new training)

Posteriors:
- **Pind** = validated_v2 `magf_focal` (inductive).
- **Ptc** = `magf_focal_tc` (transductive centering c = 0.9).
- Seeds 0–4 for both protocols.

| ID | Method | Inductive? |
|---|---|---|
| M1 | Walk argmax on Pind | inductive |
| M2 | Subject-mean (λ=1) on Pind, argmax | inductive |
| M3 | Walk argmax on Ptc | transductive (centering) |
| M4 | Walk, Ptc + q-div τ=0.5 (official fn) | transductive |
| M5 | Subject-mean on Ptc, argmax | transductive |
| M6 | Subject-mean on Ptc + q-div τ=0.5 | transductive |
| **M7** | **Shen full: subject-mean on Ptc + subject-kNN (k=5, λ_nbr=0.4, centered embedding) + q-div τ=0.5** | transductive |

Inductive comparisons (M1 vs M2) and transductive comparisons (M3, M4 vs M5–M7) are reported in **separate** tables.

For each test fold, the kNN embedding is Z = zscore_train(X_test) − 0.9·mean(zscore_train(X_test)), which is exactly the embedding the official code uses.

## 3. Outcomes and statistics

- **Metrics:** pooled-OOF walk-level metrics per seed. Primary: mF1_present. Also mF1_03 (the MoCha server-style 4-class macro-F1), accuracy and QWK. Reported as mean ± SD over seeds, plus LOCO per-cohort values.
- **Paired contrasts** (participant-cluster bootstrap, B=1000, seed 20261014; seeds averaged inside each replicate, never treated as independent):
  - C1: M2 − M1 (inductive aggregation).
  - C2: M7 − M3, and **C3: M7 − M4** (full Shen vs the fair transductive walk baseline with the same op-point).
  - C4: M5 − M3 (aggregation alone, transductive).
  - C5: M7 − M6 (kNN contribution).
  - C6: M6 − M5 (op-point contribution under aggregation).
- **Within-participant label variation** (mixed participants, n ≥ 2):
  - (i) share of participants with more than 1 distinct predicted label.
  - (ii) Z2 alignment A = a_w − a_w⁰ computed on each method's predicted labels.
  - (iii) participant-equal accuracy in mixed vs homogeneous participants, per method; for M7 − M4, the difference with bootstrap CI in each group.
- **Terminology:** A is described as "within-participant label alignment". It is **not** called validated clinical change.

## 4. Fidelity checks (must pass; reported as-is)

- **F1:** Row-order and label alignment between the OOF files, the index and the features.
- **F2:** Ptc is consistent with Pind under linear centering of the same head. Within each test fold and seed, log Pind − log Ptc is constant across rows up to a per-row constant (max deviation after removing the row mean < 1e-3). If this fails, M3–M7 are flagged.
- **F3:** The functions used are the official ones (imported from `run.py`). If import fails, a verbatim copy is used and its outputs are tested to be identical on random inputs.

## 5. Pre-specified decision rule (Q1 methodology paper)

**GO** only if all of the following hold:
- **(a)** F1–F3 pass.
- **(b)** SUBJ5: C3 (M7 − M4) mF1_present < 0 with 95% CI excluding 0. That is, the published method underperforms the fair transductive walk baseline under participant-independent evaluation.
- **(c)** LOCO: C3 is not significantly > 0.
- **(d)** In both protocols, the accuracy loss of M7 vs M4 in mixed participants has CI < 0. That is, the loss is located where within-participant label variation exists.

**NO-GO** otherwise. In particular, NO-GO if the published method matches or beats walk-level under our protocols.

GO here means "the replication supports a methodology paper narrative"; it does **not** mean Q1 acceptance. External validation remains missing in either case.

## 6. Not done

- No new models.
- No re-tuning of any published parameter.
- No H4 work.
- No hidden test.
- No Z4.
- Previous results are untouched; outputs go to `results/Z3_replication/` only.
