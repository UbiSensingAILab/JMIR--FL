# NetHealth: repeat of research questions 1 and 2 of the PSYCHE-D v37 manuscript (development analysis)

Written on 2026-12-17, after the data file and its audit were built and before any model of this analysis was trained.
Deviations, if any, are listed at the end.

## What is repeated
PSYCHE-D v37, RQ1 (prediction with each input source) and RQ2 (what wearable summaries add to other inputs), elevated
outcome, in the same form as the BCS70 repeat of 2026-12-16 (`results/bcs70_rq12/`). Source run of the v37 numbers:
`results/psyche_fl/autogluon_primary/results.json` (FedAvg) and
`results/psyche_fl/early_awareness/baselines/results.json` (pooled logistic regression; PHQ-9 score at T).
Not repeated: RQ3 to RQ6, the newly elevated outcome, per-person fine-tuning, the adaptive-question experiment.

## What is already known when this is written
- A data-only audit of the public files on 2026-12-17 (counts of people, wear days, CES-D and BDI by wave, share with
  a CES-D of 16 or higher, number of newly elevated pairs). No model was fitted and no input was related to the outcome.
- The data file was built twice before training. The first build dropped 118 wave-2 pairs whose survey date is missing
  in the file; it was deleted and rebuilt with the rule below. No model had been trained on either build.
- The final partition (58 participants, 111 assessments) has never been scored and is not in the data file.

## Data
NetHealth (University of Notre Dame; one cohort of undergraduates, 2015 to 2019), public files downloaded on
2026-12-17: basic survey (8 waves), Fitbit daily activity, Fitbit daily sleep. The files link by the study's own
anonymous participant number. 698 enrolled participants.

## Outcome, rows, timing
- Outcome: CES-D total of 16 or higher at the next CES-D wave, regardless of the total at T (matches the PSYCHE-D
  elevated outcome: PHQ-9 of 10 or higher at the next assessment regardless of the current score).
- CES-D was collected in waves 1, 2, 4, 6 and 8. Rows are (participant, T) with T = wave 2, 4 or 6 and the outcome at
  wave 4, 6 or 8. Wave 1 cannot be T: it was answered before the Fitbit was worn.
- A row needs a CES-D total at T and at the next CES-D wave, and at least 14 days with a wear share of 80% or more in
  the 90 days before the survey date of T. 629 rows from 335 participants meet this.
- All inputs are from the day before the survey date of T or earlier, or from the survey of T itself. The outcome
  follows T by a median of 372 days (256 to 539).
- Survey date of T: recorded for every row of waves 4 and 6. In wave 2 it is missing in the file for 118 of the 370
  pairs; for these the earliest recorded date of the wave (2016-01-31; the wave ran to 2016-02-23) is used, so that the
  Fitbit window cannot extend past the day on which the questionnaire was answered.
- BDI waves (2, 3, 5, 7) are not used.

## Partitions
Whole participants, stratified by "any elevated outcome", seed 20261217: fitting 45%, internal holdout 15%,
reference 5%, validation 17.5%, final 17.5% (the shares of the BCS70 analysis). The final participants were removed
from the data file when it was written. In the data file: 518 assessments from 277 participants; fitting 277
assessments (150 participants, 75 events), internal holdout 91 (51, 29 events), reference 33 (17, outcome not read),
validation 117 (59, 33 events).

## Input groups (fixed here; analogues of the PSYCHE-D groups, not the same features)
- W: 51 Fitbit summaries, 17 for each of three 30-day blocks before T: days with wear of 80% or more; mean and SD of
  steps; mean sedentary, lightly, fairly and very active minutes; mean heart rate; nights with a sleep record; mean and
  SD of minutes asleep per night; time in bed, efficiency, bedtime (mean and SD) and time out of bed of the main sleep;
  minutes awake per night. Activity summaries use only days with wear of 80% or more. PSYCHE-D W: 111 monthly Fitbit
  step and sleep summaries over 3 months.
- C: 29 items. From the entry survey: female; parental income; mother's and father's education; parents living
  together; number of siblings; race or ethnicity (5 indicators); English as first language; US citizen. From the
  survey of T: frequency of tobacco, beer, wine or liquor, recreational drugs, caffeine, club sports, exercise alone,
  exercise with others, volunteering; self-rated health; weight; dieting; major life event; student athlete; homework
  time; television time. Excluded on purpose: CES-D, BDI, anxiety scales, stress, self-esteem, loneliness, happiness,
  health satisfaction, personality, self-reported sleep (PSQI, MEQ), mental-health and sleep-disorder items, region,
  study tier, and everything from waves after T.
- Q: 4 columns as in PSYCHE-D: CES-D total at T, CES-D of 16 or higher at T, previous CES-D total (0 if none), whether
  a previous total exists.
- Seven input sets: W, C, Q, W+C, W+Q, C+Q, W+C+Q. All seven use the same rows, partitions and client assignment.

## Design (the original job code is run unchanged)
- Clients: the fitting and internal-holdout participants are assigned at random to 5 simulated groups for each seed
  (seeded permutation, 5 equal parts, as `partition.assign_clients`). The groups are not institutions.
- Model, local training, FedAvg, scaling, checks: `agp_run.job` of `scripts/psyche_fl`, called without change
  (AutoGluon 1.6.3 NN_TORCH, 4 layers of 128 units, dropout 0.1, Adam, batch size 32, 2 epochs per round, 50 rounds,
  sample-weighted mean of weights). Only the data and output folders are redirected, asserted in every job.
- Grid and selection as in the source run: learning rates 0.0001, 0.0003, 0.001, 0.003, 0.01; seeds 1 to 5; the
  learning rate with the highest mean over seeds of the best-round AUROC in the pooled holdout rows; per seed the
  round with the highest holdout AUROC. A job with constant or non-finite predictions counts as 0.5 and is reported.
  The grid is not extended if a selection lies at its edge; this is reported.
- DCFed, pooled training of the network and local training come from the same unchanged job and are by-products.
- Pooled logistic regression as in `ea_baselines.py` (L2, C from 0.0001 to 100 in half decades chosen by holdout
  AUROC, extended while at an edge, at most 6 times).
- Separate benchmark: the CES-D total at T used directly as a ranking, without a model.

## Differences from the PSYCHE-D design that cannot be removed
One university and one entry year; CES-D and about 1 year ahead (PHQ-9 and 3 months); 1 to 3 assessments per
participant in both; far fewer participants (277 against several thousand), so each simulated group fits on about 30
participants; different context items; reference set 5% of the cohort.

## Reported
- RQ1: AUROC and AUPRC of W, C and Q alone (FedAvg, mean of 5 seeds; pooled logistic regression), validation
  participants, 95% CIs from 2,000 bootstrap resamples of whole participants.
- RQ2: paired differences W+C minus C, W+Q minus Q, W+C+Q minus C+Q, AUROC and AUPRC, same resamples.
- A difference is called detectable only when its 95% CI excludes zero. No equivalence margin is set.
- One side-by-side table with the PSYCHE-D and BCS70 values and their sources. Agreement rule as in the BCS70
  protocol: RQ1, both or neither 95% CI of the FedAvg AUROC above 0.5, and the same order of the three sources; RQ2,
  both or neither interval of the paired AUROC change above zero.
- With 59 validation participants and 33 events the intervals will be wide; "not detectable" must not be read as
  "no difference".
- The validation participants are scored once by `nh_eval.py`, which refuses to run twice.
- Not an external validation of the PSYCHE-D model: nothing is transferred between the data sets.

## Deviations
1. Client assignment (2026-12-17, before any model was kept or scored). The first smoke job stopped in the DCFed
   warm-up: with about 20 holdout assessments per group, one group of seed 1 had no event in its holdout rows, and the
   unchanged job cannot calculate that group's own AUROC. The job code was not changed. The assignment rule was
   changed instead: for each seed, the seeded permutation is redrawn from the same generator until every group has at
   least one event and one non-event in its fitting rows and in its holdout rows. This needed one redraw for seed 1 and
   none for seeds 2 to 5. Partitions, rows and inputs are unchanged (checked against the audit of the first build).
   The smoke job that failed kept no prediction and scored nothing.

## Amendment 1: final evaluation (written 2026-12-17, before any final participant was read by a model or scored)
The author asked on 2026-12-17 for the NetHealth test results to be added to the comparison table, after being told
that the final partition can be opened only once.
- Final partition: the 58 participants (111 assessments) removed when the data file was written. Their inputs are
  rebuilt with the same functions as the data file; the rebuilt non-final rows must equal the data file exactly.
- Models: nothing is selected again. For each input set, FedAvg at the learning rate and, per seed, the round already
  selected in the internal holdout (`results.json`, written before this amendment). The predictions were not stored
  for final rows and the models were not saved, so the 35 selected jobs (7 input sets, 5 seeds) are trained again with
  the same unchanged job, data, clients and seeds; the final rows take the place of the validation rows in the scoring
  step and are not used in training, scaling or selection. The holdout predictions of the repeated jobs are compared
  with the stored ones and the largest absolute difference is reported.
- Pooled logistic regression: refitted on the fitting participants with the C already selected. Benchmark: CES-D
  total at T.
- Reported for the final participants: the same RQ1 and RQ2 quantities, with 95% CIs from 2,000 bootstrap resamples
  of whole participants. `nh_final_eval.py` scores once and refuses to run twice.
- The final partition is as small as the validation partition, so the intervals will again be wide. The final values
  are the confirmatory ones for NetHealth; the validation values stay development values.

