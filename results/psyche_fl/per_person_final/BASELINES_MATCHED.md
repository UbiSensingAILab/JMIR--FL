# Matched baselines for the newly elevated outcome: verification

Status: Final internal evaluation on a previously evaluated partition. Earlier models of this project were scored on these participants, which can introduce optimism; this does not replace independent external validation..
Outcome: PHQ-9 < 10 at T and PHQ-9 >= 10 at the next scheduled assessment (T + 3 study months). Every row below was computed for this outcome on these visits by `scripts/psyche_fl/ppn_eval.py`;
values are read from `results.json` of this evaluation (sets `matched` and `all`). No number is taken from the earlier elevated outcome or the five-group analysis.

| Benchmark | Present | Inputs | Fitted on | Setting chosen on | Evaluation visits |
|---|---|---|---|---|---|
| Naive rule: current PHQ-9 >= 10 | yes (row 'Always negative') | none | nothing | nothing | same |
| Current PHQ-9 score as a ranking (questionnaire benchmark) | yes | PHQ-9 at T; not a wearable input | nothing | cut on internal holdout | same |
| Pooled logistic regression | yes | W, W+H, W+Q, W+H+Q (same columns and scaling as the networks) | 2506 eligible visits of 1243 fitting participants, pooled | inverse penalty from {0.001, 0.01, 0.1, 1} by internal-holdout AUROC | same |
| Pooled LightGBM | yes | same four sets, unscaled | same fitting visits | trees {50, 200} x leaves {4, 15} by internal-holdout AUROC | same |
| Shared FedAvg, per-person fine-tuning, local only | yes | same four sets | 1243 clients (one per fitting participant) | internal holdout | same; local only on matched visits only |

The naive rule 'current PHQ-9 >= 10' predicts negative for every visit of this cohort, because the cohort is defined by a current score below 10. Its accuracy equals the share of visits without the event and it cannot rank visits (no AUROC).
Selected settings of the pooled benchmarks: Logistic regression, pooled | W: {'C': 0.001}; LightGBM, pooled | W: {'n_estimators': 50, 'num_leaves': 4}; Logistic regression, pooled | W+H: {'C': 0.001}; LightGBM, pooled | W+H: {'n_estimators': 50, 'num_leaves': 4}; Logistic regression, pooled | W+Q: {'C': 0.01}; LightGBM, pooled | W+Q: {'n_estimators': 50, 'num_leaves': 4}; Logistic regression, pooled | W+H+Q: {'C': 0.01}; LightGBM, pooled | W+H+Q: {'n_estimators': 50, 'num_leaves': 4}.

## A. Visits with earlier labels (387 visits, 254 participants, 36 events): the three training approaches and the benchmarks on the same visits

| Model | Inputs | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Naive rule: current PHQ-9 >= 10 (always negative) | none | not defined | not defined | 0.000 | 1.000 | 0.907 | 0.500 |
| Shared FedAvg | W | 0.601 (0.499 to 0.696) | 0.164 | 0.572 | 0.568 | 0.568 | 0.570 |
| Per-person fine-tuning | W | 0.539 (0.440 to 0.637) | 0.168 | 0.294 | 0.772 | 0.728 | 0.533 |
| Local only | W | 0.491 (0.392 to 0.591) | 0.126 | 0.233 | 0.786 | 0.735 | 0.510 |
| Shared FedAvg | W+Q | 0.816 (0.761 to 0.865) | 0.256 | 0.633 | 0.783 | 0.769 | 0.708 |
| Per-person fine-tuning | W+Q | 0.652 (0.556 to 0.748) | 0.208 | 0.522 | 0.738 | 0.718 | 0.630 |
| Local only | W+Q | 0.501 (0.402 to 0.599) | 0.126 | 0.306 | 0.676 | 0.642 | 0.491 |
| Current PHQ-9 score (questionnaire benchmark, no training) | PHQ-9 at T | 0.837 (0.768 to 0.899) | 0.343 | 0.778 | 0.692 | 0.700 | 0.735 |
| Logistic regression, pooled | W | 0.620 (0.504 to 0.725) | 0.153 | 0.556 | 0.687 | 0.674 | 0.621 |
| LightGBM, pooled | W | 0.589 (0.476 to 0.697) | 0.157 | 0.444 | 0.752 | 0.724 | 0.598 |
| Logistic regression, pooled | W+Q | 0.830 (0.771 to 0.883) | 0.282 | 0.556 | 0.860 | 0.832 | 0.708 |
| LightGBM, pooled | W+Q | 0.866 (0.808 to 0.915) | 0.408 | 0.694 | 0.849 | 0.835 | 0.772 |

## B. All eligible evaluation visits (776 visits, 389 participants, 109 events): separate analysis; no local-only model exists here

| Model | Inputs | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Naive rule: current PHQ-9 >= 10 (always negative) | none | not defined | not defined | 0.000 | 1.000 | 0.860 | 0.500 |
| Shared FedAvg | W | 0.615 (0.555 to 0.672) | 0.204 | 0.501 | 0.641 | 0.621 | 0.571 |
| Per-person fine-tuning; SHARED MODEL where no earlier label (fallback) | W | 0.604 (0.548 to 0.657) | 0.209 | 0.521 | 0.628 | 0.613 | 0.575 |
| Shared FedAvg | W+Q | 0.825 (0.786 to 0.860) | 0.371 | 0.866 | 0.651 | 0.681 | 0.758 |
| Per-person fine-tuning; SHARED MODEL where no earlier label (fallback) | W+Q | 0.718 (0.666 to 0.764) | 0.290 | 0.692 | 0.647 | 0.653 | 0.669 |
| Current PHQ-9 score (questionnaire benchmark, no training) | PHQ-9 at T | 0.806 (0.766 to 0.846) | 0.355 | 0.844 | 0.618 | 0.649 | 0.731 |
| Logistic regression, pooled | W | 0.625 (0.564 to 0.684) | 0.210 | 0.514 | 0.667 | 0.646 | 0.590 |
| LightGBM, pooled | W | 0.604 (0.542 to 0.664) | 0.223 | 0.541 | 0.588 | 0.581 | 0.564 |
| Logistic regression, pooled | W+Q | 0.842 (0.807 to 0.874) | 0.393 | 0.853 | 0.688 | 0.711 | 0.771 |
| LightGBM, pooled | W+Q | 0.857 (0.822 to 0.890) | 0.453 | 0.798 | 0.760 | 0.765 | 0.779 |

Thresholds: for each model the cut that maximises sensitivity + specificity - 1 on the internal-holdout visits of the same kind, fixed before evaluation. Federated rows are means of 5 seeds.
Input sets W+H and W+H+Q are in `RESULTS_TABLES.md` of this evaluation.
