# Manuscript support files, per-person study (15 December 2026)

Everything here was produced from saved predictions of the run of 2026-12-14 (`../results.json`, `../run_logs.json`; 80 jobs named `<inputs>_lr<rate>_s<seed>`). The 100-round grid was not rerun, no earlier file was changed, and the test participants were not read. All results are development results from validation participants used in earlier analyses.

| File | Content | Produced by |
|---|---|---|
| `BASELINES_MATCHED.md` | Verification that the naive rule, the current PHQ-9 score, pooled logistic regression and LightGBM exist for the newly elevated outcome on the same visits; 368-visit and 729-visit tables kept apart | `scripts/psyche_fl/ppn_support.py` |
| `CALIBRATION_TABLES.md`, `calibration.json` | Brier score, calibration intercept and slope with 95% CIs; original predictions and, separately, predictions recalibrated on the internal holdout | same |
| `calibration_matched.png`, `calibration_all.png` | Grouped calibration plots, wearable inputs | same |
| `TRIPOD_AI_CHECKLIST.md` | Item-by-item mapping to manuscript v35; adherence not claimed | written by hand |
| `FINAL_EVALUATION_DECISION_MEMO.md` | Use of the historical test partition; one locked evaluation versus nested cross-validation; what to lock | written by hand; nothing run |

Reproduction (from `scripts/psyche_fl`): `python ppn_support.py` (about 5 minutes); manuscript: `python manuscript_v35.py --force`.
