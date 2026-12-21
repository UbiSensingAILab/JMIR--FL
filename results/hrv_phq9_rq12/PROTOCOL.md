# HRV and PHQ-9 data set: the pattern of RQ1 and RQ2 in 49 people (illustration, not a replication)

Written on 2026-12-17 before any model of this analysis was fitted. Deviations, if any, are listed at the end.

## Status of this analysis
The author asked for it after being told that 49 people cannot support a claim. It is an illustration of whether the
pattern seen in PSYCHE-D, BCS70 and NetHealth (questionnaire > context > wearable; no gain from adding wearable
inputs) is visible in a fourth, very small data set. It cannot follow the protocol of the other three (fixed split,
tuning in a holdout set, 5 groups with their own holdout rows): the validation part would hold about 9 people.

## What is already known
All 49 participants were used in earlier analyses of this project (two-segment labelling, the cross-site federated
study, the sensor direction study), where no stable signal for PHQ-9 was found. There is no untouched part.

## Data
Baigutanova et al., Scientific Data 2025: 49 adults in Korea, Samsung Galaxy Watch Active 2 for 4 weeks, PHQ-9 at the
start, in the middle and at the end. Files `survey.csv` and `sensor_hrv_filtered.csv` (5-minute windows).

## Outcome, rows, timing
- One row per participant. Outcome: PHQ-9 of 5 or higher (at least mild symptoms) at the end of the 4 weeks,
  regardless of the score in the middle. A cut-off of 10 cannot be used: 4 participants reach it.
- T is the middle assessment. The file has no survey dates; T is taken as day 14 after the participant's first sensor
  window (windows more than 60 days from the participant's median time are discarded first). NOT VERIFIED: the true
  day of the middle questionnaire.
- Wearable inputs come from days 0 to 13, the outcome follows about 2 weeks later.

## Inputs
- W (17): number of windows; mean and SD over windows of heart rate, SDNN, RMSSD, pNN50, LF, HF, LF/HF and steps.
- C (12): sex, age, marital status, occupation code, earlier smartwatch use, regularity of lifestyle, exercise,
  coffee, smoking, drinking, height, weight. Excluded: insomnia (ISI), anxiety (GAD-7), chronotype (MEQ), sleep diary.
- Q (3): PHQ-9 in the middle, PHQ-9 of 5 or higher in the middle, PHQ-9 at the start.
- Seven input sets as in the other analyses.

## Models and evaluation (all settings fixed here; nothing is tuned on results)
- 10 repeats of stratified 5-fold cross-validation over participants (seeds 1 to 10).
- Pooled logistic regression: L2; inputs mean-imputed and scaled from the training participants; C chosen inside the
  training participants by 5-fold cross-validation from the grid of the other analyses (0.0001 to 100, half decades).
- FedAvg: the same AutoGluon network and client code as the other analyses (4 layers of 128 units, Adam, batch size
  32, 2 epochs per round, sample-weighted mean of weights), with the training participants of each fold assigned at
  random to 5 groups of about 8. Learning rate 0.001 and 50 rounds are fixed, with no selection, because no holdout
  set is possible. The original job is not used (its by-product steps need a holdout set with both classes in every
  group); its FedAvg loop is repeated in `hp_rq12.py`. One model seed per repeat.
- Benchmark: PHQ-9 in the middle used directly.
- Reported: AUROC and AUPRC of the out-of-fold predictions, per repeat and then averaged over the 10 repeats; 95% CIs
  from 2,000 bootstrap resamples of participants (they do not include the variation from refitting); paired
  differences W+C minus C, W+Q minus Q, W+C+Q minus C+Q.
- Shown in the Word file as a separate table, not as a column of the three-data-set tables.

## Deviations
None when written.

## Amendment 1: run with the original job (written 2026-12-17 before any model of this amendment was trained)
The author asked on 2026-12-17 that this data set be analysed with the same code as PSYCHE-D. Known when written:
the results of the first analysis above (logistic regression: questionnaire best, wearable alone below 0.5; FedAvg
with fixed settings near 0.5).
- The unchanged job `agp_run.job` is used (same network, 50 rounds, learning rates 0.0001 to 0.01, seeds 1 to 5,
  FedAvg, selection of learning rate and round in the internal holdout, 5 simulated groups), for all seven input sets.
- A single split cannot be used with 49 participants, so the job is run inside one stratified 5-fold
  cross-validation (seed 1). In each fold the test participants (about 10) are the scoring rows. Of the other 39:
  3 are the reference rows, 10 are the internal holdout (5 with and 5 without the outcome), 26 are fitting rows.
- The job needs both classes in the fitting rows and in the holdout rows of every group. Random assignment cannot
  give this at this size, so groups are built for each seed by dealing shuffled events and shuffled non-events in
  turn: each group gets 1 event and 1 non-event as holdout (2 participants) and about 5 fitting participants with at
  least 1 event.
- Selection is made inside each fold from its 10 holdout participants. The out-of-fold predictions of the 5 folds are
  joined (49 participants) and AUROC and AUPRC are calculated per seed and averaged; 95% CIs from 2,000 bootstrap
  resamples of participants. Pooled logistic regression with the same partitions (C chosen in the holdout rows).
- Each group trains on about 5 participants and each selection rests on 10 participants. The result shows whether the
  PSYCHE-D procedure can run at this size at all; it cannot support a claim about the inputs.
- Outputs: `results/hrv_phq9_rq12/original_job/`. The first analysis and its results file are kept unchanged.

## Deviations (2026-12-17)
1. Found in the smoke job of Amendment 1, before any model was kept: AutoGluon's training loader drops an incomplete
   batch, so with batch size 32 a group with fewer than 32 rows takes no training step (the job's own check
   `returned_differs` was false). The groups here have 4 to 8 participants. The unchanged job therefore cannot train
   on this data set. As in the PSYCHE-D per-person pilot (`pp_pilot.PilotClient`), the client class is replaced by one
   with a single change: batch size = min(32, rows of the training call). Everything else in the job is unchanged.
2. Consequence for the first analysis above: its FedAvg column (fixed settings, groups of about 8) came from models
   that had taken no training step. Those FedAvg values (about 0.5) are void and are replaced by the results of
   Amendment 1. The logistic regression results of the first analysis are not affected.
3. Wearable inputs (2026-12-17, before any result of Amendment 1 was scored). The job stopped in folds 4 and 5 because
   the reference inputs could not be stored as 32-bit numbers. Cause: the public file holds windows with impossible
   LF and HF power values (up to 1e46; the median over participants of the mean LF is about 2e7), so the mean and SD
   over windows are dominated by a few windows in most participants. The W inputs are redefined for Amendment 1 as
   robust summaries: number of windows; median and interquartile range over windows of heart rate, SDNN, RMSSD, pNN50,
   LF, HF, LF/HF and steps (17 inputs as before). The fold files were rebuilt with the same folds, partitions and
   groups; the jobs of folds 1 to 3 trained on the old inputs were deleted without being scored.
   Consequence: the first analysis above used the mean and SD inputs, so its W results (and W+C, W+Q, W+C+Q) are void
   as well. All reported results for this data set come from Amendment 1.
