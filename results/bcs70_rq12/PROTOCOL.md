# BCS70: repeat of research questions 1 and 2 of the PSYCHE-D v37 manuscript (development analysis)

Written on 2026-12-16, before any model of this analysis was trained. Deviations, if any, are listed at the end.

## What is repeated
PSYCHE-D v37, RQ1 (prediction with each input source) and RQ2 (what wearable summaries add to other inputs), elevated
outcome. Source run of the v37 numbers: `results/psyche_fl/autogluon_primary/results.json` (FedAvg; scripts
`agp_prepare.py`, `agp_run.py`, `agp_eval.py`; protocol `results/psyche_fl/autogluon_primary/PROTOCOL.md`), and
`results/psyche_fl/early_awareness/baselines/results.json` (pooled logistic regression; PHQ-9 score at T).
Not repeated: RQ3 to RQ6, the newly elevated outcome, the adaptive-question experiment.

## What is already known when this is written
- The validation participants of BCS70 were scored today in two development experiments with one client per
  participant (`results/bcs70_per_person/`): among them, the Malaise total at 46 alone had an AUROC of 0.862 for any
  elevated score at 51 (768 participants with all items), and monitor inputs alone were near chance for a newly
  elevated score. A scratch cross-validation in November 2026 used all participants. The validation participants are
  therefore a reused development cohort.
- The final partition (773 participants) has never been scored and is not in any data file of this analysis.

## Outcome, participants, timing
- Outcome: Malaise total of 4 or higher at the age-51 follow-up, regardless of the total at age 46 (matches the
  PSYCHE-D elevated outcome: PHQ-9 of 10 or higher at the next assessment regardless of the current score).
- Participants: the existing BCS70 development file (3,641 participants with an activity-monitor record, a valid
  Malaise total at 46 and at 51; final participants removed). One row per participant.
- Partitions: the existing ones, unchanged (seed 20261216): fitting, internal holdout, reference, validation.
- Timing. Inputs are from the age-46 sweep only. The monitor was attached in the calendar month of the age-46
  interview for 5,391 of 5,568 wearers and one month later for 170; it was then worn for up to 7 days, so the monitor
  record follows the visit by days. It precedes the outcome by 1.67 to 7.83 years (median 5.0). NOT VERIFIED: the day
  on which the paper self-completion questionnaire (Malaise items) was filled in is not in the file; only the
  interview month is. 7 wearers have an attachment month before the interview month; they are kept and flagged.

## Input groups (fixed here; they are analogues of the PSYCHE-D groups, not the same features)
- W: the 15 per-person activPAL summaries of the earlier BCS70 experiment (waking wear time, sitting, standing,
  stepping hours, steps, transitions, sitting and standing in bouts, MVPA). No sleep measure. PSYCHE-D W: 111 monthly
  Fitbit step and sleep summaries over 3 months.
- C: 28 age-46 items, one numeric column each. Demographic and socioeconomic: female; married or civil partner; lives
  with a partner; number of children in the household; number of own children; number of other household members;
  home owner; in paid work; highest qualification level (0 to 5); how well managing financially (1 to 5); weekly take
  home income. Health: height; weight; body mass index (self-reported); general state of health (1 to 5); conditions
  limit daily activities (0 none or no condition, 1 a little, 2 a lot); asthma, diabetes, cancer, high blood pressure,
  heart problems, migraine, arthritis since the last interview (7 items); taking any medicines. Lifestyle: smoking
  status (1 to 4); days per week with 30 minutes of exercise; frequency of alcohol; AUDIT-PC total.
  Excluded on purpose: the Malaise items and total, every SF-36 and well-being scale, self-reported sleep, any
  mental-health diagnosis or treatment item, region, and everything from later sweeps. PSYCHE-D C: 39 items (sex,
  race, birth year, education, body size, pregnancy, trauma, insurance, money, household, 9 comorbidities, migraine
  days, medication changes, 4 lifestyle changes). Birth year is constant in BCS70 and is not an input.
- Q: the Malaise total at 46 (1 column). PSYCHE-D Q: 4 columns (PHQ-9 score and category at T, previous score and
  whether it exists). BCS70 has no earlier comparable score in this file.
- Seven input sets: W, C, Q, W+C, W+Q, C+Q, W+C+Q. All seven use the same rows, partitions and client assignment.

## Design (the original job code is run unchanged)
- Clients: the fitting and internal-holdout participants are assigned at random to 5 simulated groups for each seed
  (same function as `partition.assign_clients`: seeded permutation, 5 equal parts); a group fits on its fitting
  participants and its holdout participants are its own held-out data. The groups are not institutions.
- Model, local training, FedAvg, scaling, checks: `agp_run.job` imported from `scripts/psyche_fl` and called without
  change (AutoGluon 1.6.3 NN_TORCH, 4 layers of 128 units, dropout 0.1, Adam, batch size 32, 2 epochs per round,
  50 rounds, sample-weighted mean of weights; scaling statistics from the fitting participants). Only the data
  folder and output folders are redirected, and the redirect is asserted in every job.
- Grid and selection as in the source run: learning rates 0.0001, 0.0003, 0.001, 0.003, 0.01; seeds 1 to 5; the
  learning rate with the highest mean over seeds of the best-round AUROC in the pooled holdout participants; per seed
  the round with the highest holdout AUROC (rounds 1 to 50). A job with constant or non-finite predictions counts as
  0.5 and is reported. The grid is not extended if a selection lies at its edge; this is reported.
- DCFed, pooled training of the network and local training are produced by the same unchanged job. They are not part
  of RQ1 or RQ2; FedAvg is the model of both questions, as in v37 Table 3. DCFed values are reported only as a
  by-product in the results file, with the statement that its reference set here is 5% of the cohort.
- Pooled logistic regression as in `ea_baselines.py`: L2, lbfgs, inputs mean-imputed and scaled from the fitting
  participants, C from 0.0001 to 100 in half decades chosen by holdout AUROC, extended by half a decade while the
  choice is at an edge (at most 6 times).
- Separate benchmark: the Malaise total at 46 used directly as a ranking, without a model.

## Differences from the PSYCHE-D design that cannot be removed
One row per participant (PSYCHE-D: 1 to 3 assessments per participant); internal holdout is 25% of the training
participants (PSYCHE-D 20%); reference set 5% of the cohort (PSYCHE-D 10% of training); validation 17.5% (15%);
Malaise Inventory and about 5 years (PHQ-9 and 3 months); thigh-worn activPAL for 7 days (Fitbit for 3 months);
different context items; event rate about 15% (31%).

## Reported
- RQ1: AUROC and AUPRC of W, C and Q alone (FedAvg, mean of 5 seeds; pooled logistic regression), validation
  participants, 95% CIs from 2,000 bootstrap resamples of participants.
- RQ2: paired differences W+C minus C, W+Q minus Q, W+C+Q minus C+Q, AUROC and AUPRC, same resamples.
- A difference is called detectable only when its 95% CI excludes zero. No equivalence margin is set for BCS70.
- One side-by-side table with the PSYCHE-D values and their source. The comparison is of the pattern of findings.
  This is not an external validation of the PSYCHE-D model: nothing is transferred between the data sets.
- The validation participants are scored once by `bcs_rq12_eval.py`, which refuses to run twice.

## Rule for "direction agrees" in the side-by-side table (added 2026-12-16 while training was running, before any score of the validation participants was calculated)
- RQ1, each source alone: agrees when both data sets have, or both do not have, a 95% CI of the FedAvg AUROC that lies
  above 0.5. Order of the three sources: agrees when the order of the FedAvg AUROC estimates is the same.
- RQ2, each of the 3 comparisons: the PSYCHE-D finding is "no gain from adding W" (the 95% CI of the paired AUROC
  change does not lie above zero). Agrees when the BCS70 interval also does not lie above zero. The sign of the
  estimate and whether the interval excludes zero are shown next to it, so that "no gain" and "a detectable loss"
  stay distinguishable.
