# Third-party material

| Material | Source | Licence | How it is used here |
|---|---|---|---|
| CARE-PD dataset | Hugging Face `vida-adl/CARE-PD`; Borealis Dataverse doi:10.5683/SP3/TWIKMK | CC BY-NC-ND 4.0 | **Not redistributed.** Downloaded by the user under the dataset terms. |
| CARE-PD code (data readers, SMPL utilities, checkpoint link) | github.com/TaatiTeam/CARE-PD, commit `9bc22b02` | MIT | Cloned at run time by the notebook; not redistributed. |
| MoCha 2026 first-place post-processing (`mocha/code/run.py`) | github.com/jlshen025/codabench, commit `a3c7ad5d226e09e9151d7ba59ce765e37315a91a` | MIT | Imported unchanged at run time. As a fallback, `z3_replication.py` contains verbatim copies of two decision functions, which remain under the original MIT licence and copyright of their author(s), as stated in the source repository's `LICENSE` file. |
| MotionAGFormer-S checkpoint | CARE-PD `Pretrained_checkpoints.zip` | as stated by its providers | Downloaded by the user; not redistributed. |
| SMPL body model (`SMPL_NEUTRAL.pkl`, J_regressor) | smpl.is.tue.mpg.de | SMPL model licence | Obtained by the user after registration; not redistributed. |

The MIT licence of the borrowed functions requires that their copyright and permission notice be preserved. Those notices are reproduced in full in the source repository; see `https://github.com/jlshen025/codabench/blob/a3c7ad5d226e09e9151d7ba59ce765e37315a91a/LICENSE`.
