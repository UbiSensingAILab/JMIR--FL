# NHANES 2011 to 2014: run with the original job of the PSYCHE-D analysis (detection; development analysis)

Written on 2026-12-17, after the data file and its audit were built and before any model of this analysis was trained.
The author asked on 2026-12-17 that NHANES be analysed with the same code as PSYCHE-D, BCS70 and NetHealth.

## What can and cannot be the same
- Same: the unchanged job `agp_run.job` (AutoGluon 1.6.3 NN_TORCH, 4 layers of 128 units, Adam, batch size 32, 2 epochs
  per round, 50 rounds, FedAvg with the sample-weighted mean of weights), 5 random simulated groups, learning rates
  0.0001 to 0.01, seeds 1 to 5, selection of learning rate and round in the internal holdout, pooled logistic
  regression as the comparison, 2,000 bootstrap resamples of participants, validation scored once.
- Cannot be the same: NHANES has one visit. The outcome is a PHQ-9 of 10 or higher at the same visit as the wrist
  accelerometer week (detection, not prediction of a later score). There is no earlier questionnaire score, so there
  is no Q input and only three input sets are run: W, C, W+C. RQ2 has one comparison: W+C minus C.

## What is already known
All these participants were used in the analysis of 2026-11-20 (`results/fl_wearable/`: repeated cross-validation;
wearable alone 0.581, age and sex 0.585, both 0.624; FedAvg with 61 sampling units 0.625). The validation part is
therefore a reused development cohort. A final part (17.5%) is set aside here and stays closed.

## Data, outcome, inputs
- 8,317 adults of the 2011-2012 and 2013-2014 cycles with at least 4 valid accelerometer days and a PHQ-9; 751 with a
  PHQ-9 of 10 or higher. One row per participant.
- W (8): the inputs of the earlier analysis: mean and SD across days of sleep, sedentary, light and brisk minutes.
- C (15): age; female; race or ethnicity (6 indicators); education level; married or living with a partner; income
  to poverty ratio; household size; born in the United States; US citizen; served in the armed forces. The earlier
  analysis used age and sex only; the larger block is used here to be an analogue of the context blocks of the other
  data sets.
- Partitions: stratified by the outcome, seed 20261217: fitting 45%, internal holdout 15%, reference 5%, validation
  17.5%, final 17.5% (removed from the data file).
- Clients: 5 random simulated groups per seed (as in PSYCHE-D), not the 61 sampling units of the earlier analysis.

## Reported
AUROC and AUPRC of W, C and W+C (FedAvg, mean of 5 seeds; pooled logistic regression); paired difference W+C minus C.
Shown apart from the tables of the three prediction data sets, because the task is detection.

## Deviations
None when written.
