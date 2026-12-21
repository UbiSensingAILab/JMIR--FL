# Input sets of the feature-reduction experiment (development only)

Written on 2026-12-15 before any model of this experiment was trained and before any validation outcome was read
for it. The choice used the documentation, the feature names, and feature-only statistics of the reference
participants (missing share and correlations; their outcomes are never read). No validation or test result was used.

## What exists in the data
- 27 documented monthly step and sleep summaries (10 step, 17 sleep).
- 84 derived trend quantities (28 x score, intercept, coefficient); their fitting window is not documented.
- 29 personal-history inputs of the earlier experiment (27 deviations + 2 indicators).
- The earlier per-person experiment used W = 27 + 84 = 111 inputs, and W+H = 140. Its results are not a matched
  comparison for this experiment and are not used here.

## Input sets
A (27 inputs, baseline): all 27 documented summaries, mean of study months T-2 to T.

B (5 inputs): mean of study months T-2 to T of
1. steps_awake_mean                          typical daily steps
2. steps_awake_sum_iqr                       day-to-day variability of steps
3. sleep_asleep_weekday_mean                 typical sleep duration (minutes asleep, weekdays)
4. sleep_main_start_hour_adj_range           variability of sleep timing (range of the start hour of main sleep)
5. sleep_ratio_asleep_in_bed_weekday_mean    sleep efficiency
Reasons: one input per distinct signal; no pair has |r| > 0.51 in the reference participants, whereas the other
sleep-duration, time-in-bed and step-intensity summaries correlate above 0.8 with one of these. For sleep timing
the range was taken instead of the IQR because the IQR is missing in 41% of reference assessments (range: 6%).

C (9 inputs): B plus
6. dev_steps_awake_mean                      change in daily steps relative to own history
7. dev_sleep_asleep_weekday_mean             change in sleep duration relative to own history
8. indicator: input 6 is defined
9. indicator: input 7 is defined
Definition of a change (unchanged code of the earlier experiment, `ppn_common.deviations`): the most recent
available monthly value in study months T-2 to T minus the mean of the same participant's strictly earlier months;
at least 2 earlier months are required; only months up to T are read; a mean of 0 minutes asleep counts as not worn.
Missing history: the change stays missing, is set to 0 after scaling, and its indicator is 0. Such assessments stay
in the analysis.

## Fixed for all 3 sets
Shared FedAvg, 1243 fitting participants as clients; network 4 x 128, dropout 0.1; 100 rounds, 2 local steps, all
clients every round; learning rates 0.01, 0.03, 0.1, 0.3; seeds 1 to 5; scaling from the reference participants;
selection in the internal holdout only (all eligible holdout assessments: learning rate by mean AUROC, per seed the
earliest best round), which is the rule the earlier experiment used for its shared-model feature contrast.
Outcome: PHQ-9 below 10 at T and 10 or higher 3 months later. PHQ-9 defines eligibility and the label only.
Evaluation: all eligible validation assessments, the same for the 3 sets. Separate subset: assessments in which
both changes are defined. Metrics: AUROC and AUPRC (mean of 5 seeds); paired differences B-A, C-A, C-B with 95%
intervals from 2000 bootstrap resamples of whole participants. No equivalence margin is set.
