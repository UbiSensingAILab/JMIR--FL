# Matched baselines for the newly elevated outcome: verification

Status: development evaluation in the validation participants of the earlier split (used before); not a final evaluation.
Outcome: PHQ-9 < 10 at T and PHQ-9 >= 10 at the next scheduled assessment (T + 3 study months). Every row below was computed for this outcome on these visits by `scripts/psyche_fl/ppn_eval.py`;
values are read from `results/psyche_fl/per_person_newly/results.json` (sets `matched` and `all`). No number is taken from the earlier elevated outcome or the five-group analysis.

| Benchmark | Present | Inputs | Fitted on | Setting chosen on | Evaluation visits |
|---|---|---|---|---|---|
| Naive rule: current PHQ-9 >= 10 | yes (row 'Always negative') | none | nothing | nothing | same |
| Current PHQ-9 score as a ranking (questionnaire benchmark) | yes | PHQ-9 at T; not a wearable input | nothing | cut on internal holdout | same |
| Pooled logistic regression | yes | W, W+H, W+Q, W+H+Q (same columns and scaling as the networks) | 2506 eligible visits of 1243 fitting participants, pooled | inverse penalty from {0.001, 0.01, 0.1, 1} by internal-holdout AUROC | same |
| Pooled LightGBM | yes | same four sets, unscaled | same fitting visits | trees {50, 200} x leaves {4, 15} by internal-holdout AUROC | same |
| Shared FedAvg, per-person fine-tuning, local only | yes | same four sets | 1243 clients (one per fitting participant) | internal holdout | same; local only on matched visits only |

The naive rule 'current PHQ-9 >= 10' predicts negative for every visit of this cohort, because the cohort is defined by a current score below 10. Its accuracy equals the share of visits without the event and it cannot rank visits (no AUROC).
Selected settings of the pooled benchmarks: Logistic regression, pooled | W: {'C': 0.001}; LightGBM, pooled | W: {'n_estimators': 50, 'num_leaves': 4}; Logistic regression, pooled | W+H: {'C': 0.001}; LightGBM, pooled | W+H: {'n_estimators': 50, 'num_leaves': 4}; Logistic regression, pooled | W+Q: {'C': 0.01}; LightGBM, pooled | W+Q: {'n_estimators': 50, 'num_leaves': 4}; Logistic regression, pooled | W+H+Q: {'C': 0.01}; LightGBM, pooled | W+H+Q: {'n_estimators': 50, 'num_leaves': 4}.

## A. Visits with earlier labels (368 visits, 243 participants, 29 events): the three training approaches and the benchmarks on the same visits

| Model | Inputs | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Naive rule: current PHQ-9 >= 10 (always negative) | none | not defined | not defined | 0.000 | 1.000 | 0.921 | 0.500 |
| Shared FedAvg | W | 0.648 (0.538 to 0.754) | 0.149 | 0.655 | 0.596 | 0.601 | 0.626 |
| Per-person fine-tuning | W | 0.557 (0.438 to 0.679) | 0.227 | 0.372 | 0.785 | 0.753 | 0.579 |
| Local only | W | 0.517 (0.399 to 0.643) | 0.212 | 0.276 | 0.771 | 0.732 | 0.523 |
| Shared FedAvg | W+Q | 0.806 (0.727 to 0.870) | 0.257 | 0.648 | 0.775 | 0.765 | 0.712 |
| Per-person fine-tuning | W+Q | 0.630 (0.519 to 0.740) | 0.251 | 0.503 | 0.729 | 0.711 | 0.616 |
| Local only | W+Q | 0.529 (0.414 to 0.655) | 0.199 | 0.393 | 0.650 | 0.630 | 0.522 |
| Current PHQ-9 score (questionnaire benchmark, no training) | PHQ-9 at T | 0.773 (0.694 to 0.841) | 0.182 | 0.759 | 0.652 | 0.660 | 0.705 |
| Logistic regression, pooled | W | 0.649 (0.527 to 0.765) | 0.156 | 0.552 | 0.743 | 0.728 | 0.648 |
| LightGBM, pooled | W | 0.647 (0.533 to 0.755) | 0.152 | 0.483 | 0.791 | 0.766 | 0.637 |
| Logistic regression, pooled | W+Q | 0.813 (0.734 to 0.881) | 0.262 | 0.586 | 0.838 | 0.818 | 0.712 |
| LightGBM, pooled | W+Q | 0.803 (0.723 to 0.872) | 0.273 | 0.552 | 0.811 | 0.791 | 0.681 |

## B. All eligible validation visits (729 visits, 361 participants, 94 events): separate analysis; no local-only model exists here

| Model | Inputs | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Naive rule: current PHQ-9 >= 10 (always negative) | none | not defined | not defined | 0.000 | 1.000 | 0.871 | 0.500 |
| Shared FedAvg | W | 0.631 (0.567 to 0.688) | 0.190 | 0.547 | 0.670 | 0.654 | 0.608 |
| Per-person fine-tuning; SHARED MODEL where no earlier label (fallback) | W | 0.624 (0.559 to 0.686) | 0.243 | 0.577 | 0.657 | 0.646 | 0.617 |
| Shared FedAvg | W+Q | 0.828 (0.786 to 0.865) | 0.374 | 0.826 | 0.674 | 0.694 | 0.750 |
| Per-person fine-tuning; SHARED MODEL where no earlier label (fallback) | W+Q | 0.725 (0.667 to 0.779) | 0.314 | 0.691 | 0.665 | 0.669 | 0.678 |
| Current PHQ-9 score (questionnaire benchmark, no training) | PHQ-9 at T | 0.795 (0.749 to 0.838) | 0.302 | 0.840 | 0.613 | 0.642 | 0.727 |
| Logistic regression, pooled | W | 0.634 (0.568 to 0.695) | 0.192 | 0.543 | 0.682 | 0.664 | 0.612 |
| LightGBM, pooled | W | 0.627 (0.566 to 0.687) | 0.194 | 0.489 | 0.638 | 0.619 | 0.564 |
| Logistic regression, pooled | W+Q | 0.839 (0.796 to 0.877) | 0.405 | 0.798 | 0.707 | 0.719 | 0.752 |
| LightGBM, pooled | W+Q | 0.843 (0.799 to 0.882) | 0.441 | 0.755 | 0.770 | 0.768 | 0.763 |

Thresholds: for each model the cut that maximises sensitivity + specificity - 1 on the internal-holdout visits of the same kind, fixed before evaluation. Federated rows are means of 5 seeds.
Input sets W+H and W+H+Q are in `results/psyche_fl/per_person_newly/RESULTS_TABLES.md` (Tables A and C).
