# Locked plan: final internal evaluation on a previously evaluated partition

Study: per-person federated learning for a newly elevated PHQ-9 score (PSYCHE-D; manuscript working copy v35).
Written 2026-12-15, before any test row of this study was read. Status: **locked, awaiting the first author's explicit approval; Phase 2 has not been run.**
Nothing in this plan was chosen with test data. After approval nothing in it changes; a change needs a new plan, a new lock and a statement in the report.

## 1. Audit of what is being evaluated

| Item | Artifact | Identifier |
|---|---|---|
| Development protocol | `results/psyche_fl/per_person_newly/PROTOCOL.md` (revision 3) | sha256 `5c94ebf3...eaba86`; approved by the first author only (`APPROVAL.json`, 2026-12-15); the supervisor has not reviewed it |
| Decisions | `results/psyche_fl/per_person_newly/DECISION_LOG.md` | |
| Development data file | `research_datasets/psyche_fl/per_person_newly/data.npz` | sha256 `8b99663b...bee66486`; contains no test participant (`data_audit.json`) |
| Development run | `research_datasets/psyche_fl/per_person_newly/runs/` (80 files), logs in `results/psyche_fl/per_person_newly/run_logs.json` | run of 2026-12-14; job ids `<inputs>_lr<rate>_s<seed>`; inputs W, WH, WQ, WHQ; rates 0.01, 0.03, 0.1, 0.3; seeds 1-5 |
| Development results and selection | `results/psyche_fl/per_person_newly/results.json` | sha256 `8702b25b...a8b36` |
| Calibration and frozen recalibration constants | `results/psyche_fl/per_person_newly/manuscript_support/calibration.json` | |
| Code | `scripts/psyche_fl/ppn_common.py`, `ppn_fl.py`, `ppn_eval.py`, `ppn_support.py`, `ppn_final.py` and the data modules | uncommitted (last commit 311c44d); checksums in `LOCK.json` |
| Preprocessing | mean and SD of every input from the features of the 167 reference participants (outcomes not read); missing values 0 after scaling | `ppn_fl.scaler` |

Selected models (from `results.json`, key `selection`; all selected on the internal holdout, 318 participants):

| Inputs | Shared FedAvg, matched visits | Shared FedAvg, all visits | Per-person fine-tuning | Local only |
|---|---|---|---|---|
| W (primary) | rate 0.1; rounds 89, 91, 100, 85, 59 | rate 0.3; rounds 39, 51, 43, 51, 90 | rate 0.1; 1 step; rounds 50, 70, 60, 55, 60 | rate 0.3; 50 steps |
| W+H | rate 0.3; rounds 97, 90, 67, 83, 98 | rate 0.3; rounds 58, 69, 67, 35, 100 | rate 0.1; 1 step; rounds 45, 80, 100, 60, 70 | rate 0.1; 20 steps |
| W+Q | rate 0.3; rounds 98, 83, 62, 87, 82 | rate 0.3; rounds 97, 83, 78, 80, 82 | rate 0.1; 1 step; rounds 60, 65, 55, 60, 50 | rate 0.3; 50 steps |
| W+H+Q | rate 0.3; rounds 79, 99, 59, 66, 58 | rate 0.3; rounds 99, 100, 73, 68, 87 | rate 0.1; 1 step; rounds 65, 60, 50, 70, 50 | rate 0.1; 20 steps |

Rounds are listed for seeds 1 to 5.

### Earlier use of the test partition (confirmed)
- The 489 test participants were scored by the earlier multilayer perceptron models after every training round (`scripts/psyche_fl/run_experiments.py` lines 70 and 92; `evaluation.py` line 53; `importance.py` line 36), in 3 analyses (first run with fixed rounds, main comparison, worsening outcome).
- Those results informed a design decision: `results/psyche_fl/README.md` (section "Disclosure: first run") records that early stopping and a lower learning rate were added "after test-set results of the first run had been seen".
- No model of the per-person study, and no analysis of the newly elevated outcome, has scored them; every later script removes them before writing data.
- The partition is therefore neither untouched nor external. The report will say so.

### Point found in the audit that needs the author's attention
**No model weights were saved by the development run; only predictions were saved.** The selected "checkpoints" therefore exist as (code, data, learning rate, seed, round), not as weight files. The plan handles this without any new choice: the selected jobs are run again with the same code and data, and the run is accepted only if the regenerated predictions for all fitting, holdout and reference rows equal the saved development predictions (tolerance 1e-9) before any evaluation number is computed. The dry run showed exact agreement (section 7). This is a regeneration of the same models, not a rerun of the development grid: 40 of the 80 jobs are regenerated, nothing is selected again.

## 2. Fixed elements
- Outcome: PHQ-9 < 10 at T (study month 3, 6 or 9) and PHQ-9 >= 10 at the next scheduled assessment, T + 3 study months. A questionnaire result, not a diagnosis.
- Eligible visit: PHQ-9 < 10 at T, target score present, at least one monthly wearable record in months T-2..T.
- Clients: one simulated client per fitting participant (1243); simulation on one computer.
- Network: inputs -> 128 x 4 -> 2, dropout 0.1, cross-entropy, full-batch SGD, 2 local steps, 100 rounds, all clients every round.
- Not changed after locking: learning-rate grid (kept at 0.01-0.3 although 7 of 8 shared-model selections lie at its upper edge), inputs, selected rates and rounds, fine-tuning rule (1 step, selected learning rate, no dropout), local-only steps, recalibration constants, cuts.
- Fitting, internal holdout and reference participants are those of the development study. The development validation participants take no part in the final evaluation.

## 3. Comparisons
**Primary:** per-person fine-tuning minus shared FedAvg, wearable inputs (W), AUROC, paired on eligible test visits whose participant has at least one earlier eligible visit with an outcome observed by T ("visits with earlier labels"). Both models are scored on the same visits. The shared model in this comparison is the one selected on holdout visits of the same kind.
- Local only: reported on the same visits, with its paired difference from shared FedAvg.
- **All-visit analysis (separate table):** every eligible test visit. Per-person fine-tuning uses the shared FedAvg model for visits without earlier labels; the row is labelled "shared model where no earlier label" and the number of such visits is reported. No local-only prediction is assigned and no local-only row is shown.
- Benchmarks on the same visits, with input sets labelled: the rule "current PHQ-9 >= 10" (negative for every visit of this cohort by definition; reference for accuracy only); the current PHQ-9 score as a ranking (questionnaire benchmark, not a wearable input; AUROC, AUPRC and threshold metrics only, never calibration); pooled logistic regression and pooled LightGBM with inputs W, W+H, W+Q, W+H+Q, settings as chosen on the internal holdout in development (checked against `LOCK.json`).
- Secondary input sets (W+H, W+Q, W+H+Q) and the feature question (shared FedAvg W+H minus W, all eligible visits) are reported as in the development tables and labelled secondary.

## 4. Metrics, seeds, uncertainty
- Primary: paired difference in AUROC with a 95% CI from 2000 bootstrap resamples of whole participants (seed 20261215); both sides use the same resamples.
- Secondary: AUPRC; Brier score, calibration intercept and slope of the original predictions with participant-bootstrap CIs and grouped plots; the same after the recalibration fitted on the internal holdout (reported separately). With few events the calibration of the matched visits is descriptive.
- Threshold results: sensitivity, specificity, accuracy, balanced accuracy at the cut fixed per model and seed on the internal holdout (stored in `results.json`, `threshold_by_seed`; the script asserts that the cuts used equal the stored cuts). Fixed share: the 10% of visits with the highest scores flagged (rule of the development protocol). No other threshold is reported.
- Seeds 1-5: each metric per seed, then the mean. Seeds are never pooled as additional participants.
- Reading rule, set now: a difference is called detected only if its 95% CI excludes zero. If the CI includes zero, the result is reported as "a difference was not established"; no equivalence or non-inferiority is claimed, because no margin was set. No winner is selected.
- Counts: participants, visits and events of the test partition are reported as found. Development denominators (361/729/94 and 243/368/29) are not reused.

## 5. Phase 2 procedure (one run)
1. Checks before any test row is read: approval file matches the checksums of this plan and of `LOCK.json`; code, development data and development results match `LOCK.json`; the evaluation has not been started before.
2. Test rows are built from the cached data set by the same functions that built the development rows (the dry run showed that these functions reproduce the development validation rows exactly).
3. Checks on the test rows: no participant shared with fitting, holdout or reference; wearable inputs recomputed from months up to T equal the stored inputs; the personal-history inputs do not change when months after T are blanked; every adaptation label belongs to the same participant and to a visit whose outcome date (T_s + 3) is at or before T. The outcome at T + 3 is used only as the evaluation label.
4. Regeneration of the 40 selected jobs and the equality check of section 1.
5. Frozen selection, cuts and benchmarks applied; tables, calibration and plots written.

Command (from `scripts/psyche_fl`): `python ppn_final.py --final` (about 45 minutes).
Outputs, all new: `results/psyche_fl/per_person_final/` (`results.json`, `RESULTS_TABLES.md`, `BASELINES_MATCHED.md`, `CALIBRATION_TABLES.md`, `calibration.json`, 2 plots, `REPRODUCIBILITY_LOG.json`, summary) and participant-level predictions in `research_datasets/psyche_fl/per_person_final/` (git-ignored). No existing file is overwritten; v35 and the manuscript claims are not changed.

## 6. Rules after the run
- The run is made once. The script writes a start marker before reading test rows and refuses to start again.
- Technical failure before `results.json` is written (no metric seen): the same locked code may be started again after the author removes the marker; the failure is recorded in the report. If the code must change, a new lock is needed and the change is disclosed.
- After results exist: no rerun, no change of protocol, no new selection. Negative and inconclusive results are reported in full.
- Label of the report: "Final internal evaluation on a previously evaluated partition", with the statements that earlier use of the partition can introduce optimism and that the evaluation does not replace independent external validation.

## 7. Dry run (development data only)
See `DRY_RUN_REPORT.json`. The validation participants were removed from the data, rebuilt from the source, appended as a held-back partition and scored by the code path of Phase 2.
Result of 2026-12-15 (12 minutes): passed.
- The frozen selection returns the selected development predictions (80 prediction vectors identical).
- The row builder reproduces the 1073 development validation rows exactly (outcome, T, all input blocks).
- No participant shared between the stand-in partition and fitting, holdout or reference; 28,971 wearable window values recomputed from months up to T equal the stored inputs; the personal-history inputs are unchanged when later months are blanked.
- The 20 regenerated jobs (inputs W and W+Q) equal the saved development predictions with a largest difference of 0.
- All 100 cuts equal the stored cuts; benchmark settings equal the development settings.
- Scoring the stand-in returns the development results exactly, including the primary difference of -0.091 (95% CI -0.212 to 0.022), the benchmarks and the calibration tables. These are development numbers reproduced as a test of the code; they are not new results.
- Not exercised by the dry run: regeneration of the 20 jobs with inputs W+H and W+H+Q (same code path; secondary input sets). If their equality check fails in Phase 2, the run stops before any metric is computed and section 6 applies.

## 8. Open points (not blockers for the run; they limit how the result may be described)
1. The development protocol was approved by the first author only; the supervisor has not reviewed it. The final report will state who approved the plan.
2. Weights were not saved (section 1); regeneration with an equality check is used.
3. The learning-rate grid is kept although the shared model was selected at its upper edge; the result is conditional on this grid.
4. Events will be few (development: 29 among visits with earlier labels), so the primary interval will be wide and may be inconclusive.
5. The code is uncommitted; `LOCK.json` holds its checksums.
