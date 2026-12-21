# Per-person federated learning for a newly elevated PHQ-9 score: analysis protocol (proposal)

Status: **proposal of 2026-12-15, revision 3 (personalized model, accuracy and threshold rules, tables). Approved on 2026-12-15 by the first author alone for the 100-round grid and the development evaluation (scope "full"), with the recommended settings of `DECISION_LOG.md`; the supervisor has not yet reviewed these choices and is to be informed with the results. The test participants stay closed.** Before this approval no model of this study had been trained on participant data and no
outcome had been scored. Real-data runs are blocked in code until `APPROVAL.json` names this file's checksum.
This study is separate from the five-group experiment and from the 100-participant pilot; their results are not
results of this study.

## 1. Questions
1. **Main:** does personalized federated learning (the shared model adapted to a person with that person's earlier
   labels) predict a newly elevated PHQ-9 score better than the shared FedAvg model, on the same eligible visits with
   earlier labels and with identical inputs?
2. On those same visits, how does training on one person's data only compare, and how many visits does it cover?
3. **Separately:** under one and the same model, do features measured relative to a person's own history improve
   the prediction over the ordinary step and sleep summaries?

## 2. Cohort, outcome, partitions (counts from `data_audit.json`, labels counted for fitting and holdout only)
- Eligible visit: PHQ-9 < 10 at the prediction time T (study month 3, 6 or 9). Outcome: PHQ-9 >= 10 at month T + 3.
  A score of 10 or higher is a questionnaire result, not a diagnosis.
- Fitting: **1243 participants, 2506 visits, 306 positive (12.2%)**; each participant is exactly one simulated client
  (438 clients with 1 visit, 347 with 2, 458 with 3). 1124 clients (90%) hold a single outcome class.
- Internal holdout (all selection): 318 participants, 627 visits, 88 positive.
- Reference (features only, for scaling): 167 participants, 334 visits.
- Evaluation: see section 3.

## 3. Evaluation design: split and run history, and the choice to confirm
History that must be disclosed:
- Validation participants (361 with 729 eligible visits): scored many times, including for this outcome with
  wearable inputs (five-group study, simple baselines, earlier MLP follow-ups).
- Test participants (489): scored after every round by the earlier MLP models in 3 analyses of the elevated and the
  worsening outcome. No analysis of the newly elevated outcome scored them (the newly elevated scripts assert this).
  They are not unseen and must not be called so.
- An exploratory personal-baseline experiment of 2026-12-09 (elevated outcome, 3 deviations, 5 groups, MLP) used the
  validation participants and found no clear improvement (AUROC change -0.006, 95% CI -0.015 to +0.002). The
  direction of the present primary comparison was therefore partly visible beforehand.

Two admissible designs; one has to be confirmed before any outer evaluation:
- **A (proposed).** Fit on the fitting participants, select everything on the internal holdout, report a
  *development evaluation* in the validation participants, then lock every rule and model and evaluate **once** in
  the test participants after explicit approval, with the history above stated.
- **B.** Nested cross-validation grouped by participant over the 2762 non-test participants (5 outer folds; inside
  each, the same fitting / holdout / reference roles), all rules fixed before the outer folds are scored.
Neither design is external validation; a new partition of the same cohort does not create it.

## 4. Inputs
- **W** (ordinary): the 111 monthly step and sleep summaries, mean of months T-2 .. T (unchanged from earlier work).
- **H** (personal history, 29 inputs): for each of the 27 documented aggregate statistics, the most recent monthly
  value in T-2 .. T minus the mean of the same participant's strictly earlier months, defined only with at least 2
  earlier months; plus 2 flags (any step deviation defined, any sleep deviation defined). Months after T and the
  target visit are never read; a mean of 0 minutes asleep counts as missing. Computed per participant from that
  participant's own values, so it can be computed on a device.
- Missing history: the deviation stays missing and becomes 0 after scaling; the flags tell the model. Deviations are
  defined for 76% of the values of eligible visits (60% at month 3, 82% at month 6, 88% at month 9).
  "History available" = the 3 core deviations (steps while awake, minutes asleep on weekdays and on weekends) are
  defined: 2027 of 2506 fitting visits, 597 of 729 validation visits.
- **Input set of the main comparison: W** (identical for the shared, personalized and local-only models). The feature
  question contrasts W with W+H. Secondary input sets: W+Q and W+H+Q (Q = PHQ-9 at T and one quarter earlier).
- Scaling: mean and SD from the reference participants' features; the same constants on every client.

## 5. Model and training regimes
One architecture for all regimes, written in plain PyTorch: inputs -> 128 -> 128 -> 128 -> 128 -> 2, rectified linear
units, dropout 0.1, cross-entropy, SGD (64,130 weights for W). It has the layer sizes of the network of the
five-group study but is a separate implementation and is not called AutoGluon.
1. **FedAvg (shared model):** every round each client takes 2 full-batch SGD steps on its own visits from the global
   weights; the server averages the weights by number of visits. **100 federated rounds** (setting from the meeting
   with the supervisor, 2026-12-15), with the full eligible fitting cohort of 1243 clients; all clients take part in
   every round (proposal, decision D-4). The round reported is chosen within these 100 rounds on the internal holdout. Learning rates 0.01, 0.03, 0.1, 0.3; seeds 1 to 5.
2. **Personalized FL (shared starting point, then individual fine-tuning):** for a prediction for person p at time
   T, a separate copy of the shared FedAvg checkpoint is made for that person and prediction date, and **all weights
   of that copy** are trained for 1, 2, 5 or 10 full-batch SGD steps (learning rate of the run, no dropout) on that
   person's earlier records whose outcome was already known at T (the support visits defined below). It is not an
   adjustment of the output bias only. A copy is used for that one prediction and discarded; it is never uploaded,
   never averaged, and never read by another person's copy. Tests show that changing one person's records changes
   only that person's copy and leaves the shared model and every other copy bit-for-bit unchanged, and that each
   copy equals the result of training that person alone.
3. **Local only:** the same architecture, started from the seed's untrained initial weights and trained for 5, 20
   or 50 steps on the same support visits only. It uses no shared learned weights (a test shows that changing every
   other participant's labels leaves its predictions unchanged); only the scaling constants are common.
DCFed is not part of this study unless its soft-label form is asked for.

### What a new person has at the prediction time
- Wearable history (months <= T): always usable, and it is all that H needs. No label is involved.
- Labels: only outcomes already observed. The **support** of a visit at T is the same participant's earlier
  eligible visits with T_s + 3 <= T. Visits at month 3 have none (cold start).
- Coverage: 368 of 729 validation visits (243 of 361 participants) have support; 309 of 627 holdout visits.
- **Structural limit found in the audit:** every support set holds a single outcome class (1263 of 1263 supported
  fitting visits, 309 of 309 holdout visits; 36 and 11 of them hold a positive label). The reason is the
  eligibility rule: the latest support label is the score at T of the visit being predicted, which is below 10.
  Both regimes are kept as specified. No visit is dropped to change their result, and no expectation about their
  result is written into this protocol. Widening support to all earlier visits whatever the score at T would give
  support to 1411 instead of 1263 fitting visits, of which 67 would hold two classes, and would adapt the model on a
  different target; it is not adopted (decision D-3).
- How the regimes are evaluated:
  - **Matched visits** (visits with earlier labels; 368 of 729 validation visits, 243 of 361 participants): the
    shared, personalized and local-only models are scored on exactly these visits with the same inputs. This is the
    set of the main comparison. Coverage is printed beside every result.
  - **All visits, reported separately:** the shared model, and the personalized model with the shared model used
    where no earlier label exists (fallback). Local only has no model for such visits and is not given an all-visit
    result.
  - **Cold-start visits** (no earlier labels): shared model only.
  - The fine-tuning grid has no 0-step option, so the personalized model cannot coincide with the shared model.

## 6. Selection (internal holdout only)
- Main comparison: the shared, personalized and local-only models are each chosen by the AUROC of the **holdout
  visits with earlier labels** (309 of 627), so that all 3 are tuned on the same kind of visits by the same rule:
  per seed the earliest best round (>= 1), mean over seeds, best learning rate, and in the same way the fine-tuning
  steps (personalized) or the local steps (local only).
- Feature question: the shared model is chosen by the AUROC of all holdout visits, separately for W and for W+H.
- A selection at an edge of a grid is reported. Nothing is selected on evaluation visits.

## 7. Benchmarks, measures and comparisons
- Benchmarks on the same visits: PHQ-9 score at T as a ranking without training; pooled logistic regression;
  pooled LightGBM (fitted on the fitting visits, tuned on the holdout, same inputs). The rule "PHQ-9 >= 10 at T"
  is not a benchmark: it is 0 for every eligible visit.
- **Primary metric and main paired comparison: AUROC, personalized FL minus shared FedAvg, input set W, matched
  visits.** Reading: personalization improves the prediction if the 95% CI lies above 0, lowers it if the CI lies
  below 0, and otherwise no difference is shown. No margin is set (decision D-5). AUROC stays the primary metric
  unless the supervisor approves a change; accuracy is reported beside it.
- Local only minus shared FedAvg on the same matched visits, same inputs, with its coverage.
- **Feature question (separate analysis, not part of the personalization comparison): shared FedAvg with W+H minus
  shared FedAvg with W, all eligible visits**, repeated on history-available visits and with the pooled benchmarks.

### 7.1 Accuracy and the threshold
- Accuracy = (true positives + true negatives) / number of scored visits, at a stated cut: a visit is called
  positive when its score is at or above the cut.
- **Threshold rule (fixed here, before any evaluation):** for each method and seed, the cut is the score that
  maximizes sensitivity + specificity - 1 on the **internal-holdout visits of the same kind** as the cohort being
  reported (for the main comparison: holdout visits with earlier labels). Ties go to the lowest such cut. If no cut
  does better than chance on the holdout, the method calls every visit negative and this is reported. The rule
  balances sensitivity and specificity; it does not maximize raw accuracy, which with about 1 positive in 8 visits
  would favour calling everyone negative. The cut is never chosen or changed after validation or test outcomes
  are seen; a test confirms that evaluation outcomes cannot alter any cut or setting.
- Reported for every method and cohort: visits, distinct participants, positives, true positives, false positives,
  true negatives, false negatives, accuracy, balanced accuracy, sensitivity, specificity, precision, AUROC, AUPRC,
  and the cut actually used by each seed.
- **Always-negative baseline** and **PHQ-9 score at T as a ranking** on the same visits. The always-negative
  accuracy is recomputed from the positives of each cohort; a figure from the full validation cohort is never
  carried over to the visits with earlier labels.

### 7.2 Seeds and uncertainty
- Each of the 5 seeds is one trained model scored on the same visits. For every seed the cut, the 4 counts and all
  rates are computed separately and the **mean over the 5 seeds** is reported (the counts can therefore be
  fractions). The 5 sets of predictions are never stacked as if they came from 5 times as many people.
- 95% CI: 2000 bootstrap draws of **whole participants**; within a draw every seed's metric is recomputed on the
  drawn visits (cut fixed) and the seeds are averaged; both sides of a comparison use the same draws. Paired
  intervals are given for personalized FL minus shared FedAvg in AUROC (primary), accuracy and balanced accuracy.

### 7.3 Check-in quota
The 10% rule is a **quota**: in each cohort the same number of slots (10% of its visits, rounded) is given to every
method, the highest scores fill them, and tied scores share the remaining slots at random without reference to the
outcome. It is not a probability cut of 0.10. Reported: slots, cases found, cases missed, false flags, for every
method, the PHQ-9 score at T, and random selection.

### 7.4 Other descriptive results
Cold-start visits; the all-visit analysis, with the personalized row labelled "shared model where no earlier
label" and no local-only row (no score is produced where no local model exists); the main comparison with W+H, W+Q
and W+H+Q; calibration intercept, slope and Brier score; convergence by round.
- Bytes are **modeled payloads** (float32 weights, one 4-byte count), per client and in total; local only: 0;
  personalization adds none.
- Table layout: `RESULTS_TABLE_LAYOUT.md` (Tables A to E; every metric cell blank until the authorized run).

## 8. Order of work
Approval is never general: `APPROVAL.json` must name the checksum of this exact file and one scope. Scope "full"
covers the grid and the development evaluation only; it does not open the test participants, and no code path of
this study reads them (they are absent from the data file).
1. Synthetic checks (done, `test_ppn.py`). 2. Optional and not requested at present: a 10-round timing run (scope
"benchmark", nothing scored); it is not a condition for the main run. 3. After approval of scope "full": the grid (4 input sets x 4 rates x 5 seeds = 80 jobs),
selection, development evaluation. 4. Final evaluation only by a further explicit approval (design A).

## 9. Reproduction
```
cd scripts/psyche_fl
python ppn_prepare.py                 # data file and counts (no training)
python -m pytest test_ppn.py -q       # 35 synthetic checks
python ppn_eval.py --layout           # blank results tables
python ppn_fl.py --synthetic && python ppn_eval.py --synthetic
python ppn_fl.py --benchmark          # blocked until approved
python ppn_fl.py --run && python ppn_eval.py   # blocked until approved
```
