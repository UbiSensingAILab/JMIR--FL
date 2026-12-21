# Results tables: layout (no experiment has been run; every metric cell is blank)

Cohort: validation participants of the earlier split (development evaluation). Counts of visits and participants come from `data_audit.json`; positives and all metrics are filled only by the authorized run (`python ppn_eval.py`).
TP, FP, TN, FN and the rates are means over the 5 seeds at each seed's own cut, chosen on internal-holdout visits of the same kind.

### Table A. MAIN COMPARISON: eligible evaluation visits with earlier labels (same visits, identical inputs)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized | W | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| local | W | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized | W+H | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| local | W+H | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized | W+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| local | W+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized | W+H+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| local | W+H+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H+Q | 368 | 243 |  |  |  |  |  |  |  |  |  |  |  |  |  |

### Table B. Paired differences on the visits of Table A (95% CI from draws of whole participants)

| Comparison | Inputs | AUROC difference (primary) | Accuracy difference | Balanced accuracy difference |
|---|---|---|---|---|
| Personalized FL minus shared FedAvg (MAIN) | W |  |  |  |
| Local only minus shared FedAvg | W |  |  |  |
| Personalized FL minus shared FedAvg | W+H |  |  |  |
| Local only minus shared FedAvg | W+H |  |  |  |
| Personalized FL minus shared FedAvg | W+Q |  |  |  |
| Local only minus shared FedAvg | W+Q |  |  |  |
| Personalized FL minus shared FedAvg | W+H+Q |  |  |  |
| Local only minus shared FedAvg | W+H+Q |  |  |  |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T |  |  |  |  |
| fedavg | W |  |  |  |  |
| personalized | W |  |  |  |  |
| local | W |  |  |  |  |
| fedavg | W+H |  |  |  |  |
| personalized | W+H |  |  |  |  |
| local | W+H |  |  |  |  |
| fedavg | W+Q |  |  |  |  |
| personalized | W+Q |  |  |  |  |
| local | W+Q |  |  |  |  |
| fedavg | W+H+Q |  |  |  |  |
| personalized | W+H+Q |  |  |  |  |
| local | W+H+Q |  |  |  |  |
| Logistic regression, pooled | W |  |  |  |  |
| LightGBM, pooled | W |  |  |  |  |
| Logistic regression, pooled | W+H |  |  |  |  |
| LightGBM, pooled | W+H |  |  |  |  |
| Logistic regression, pooled | W+Q |  |  |  |  |
| LightGBM, pooled | W+Q |  |  |  |  |
| Logistic regression, pooled | W+H+Q |  |  |  |  |
| LightGBM, pooled | W+H+Q |  |  |  |  |

### Table C. All eligible evaluation visits (separate analysis; personalized FL uses the shared model where no earlier label exists; local only has no model there and is not shown)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W+H | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W+H+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H+Q | 729 | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T |  |  |  |  |
| fedavg | W |  |  |  |  |
| personalized, shared model where no earlier label | W |  |  |  |  |
| fedavg | W+H |  |  |  |  |
| personalized, shared model where no earlier label | W+H |  |  |  |  |
| fedavg | W+Q |  |  |  |  |
| personalized, shared model where no earlier label | W+Q |  |  |  |  |
| fedavg | W+H+Q |  |  |  |  |
| personalized, shared model where no earlier label | W+H+Q |  |  |  |  |
| Logistic regression, pooled | W |  |  |  |  |
| LightGBM, pooled | W |  |  |  |  |
| Logistic regression, pooled | W+H |  |  |  |  |
| LightGBM, pooled | W+H |  |  |  |  |
| Logistic regression, pooled | W+Q |  |  |  |  |
| LightGBM, pooled | W+Q |  |  |  |  |
| Logistic regression, pooled | W+H+Q |  |  |  |  |
| LightGBM, pooled | W+H+Q |  |  |  |  |

### Table D. Visits without earlier labels (shared model only)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+Q | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H+Q | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+Q | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+Q | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H+Q | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H+Q | 361 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T |  |  |  |  |
| fedavg | W |  |  |  |  |
| fedavg | W+H |  |  |  |  |
| fedavg | W+Q |  |  |  |  |
| fedavg | W+H+Q |  |  |  |  |
| Logistic regression, pooled | W |  |  |  |  |
| LightGBM, pooled | W |  |  |  |  |
| Logistic regression, pooled | W+H |  |  |  |  |
| LightGBM, pooled | W+H |  |  |  |  |
| Logistic regression, pooled | W+Q |  |  |  |  |
| LightGBM, pooled | W+Q |  |  |  |  |
| Logistic regression, pooled | W+H+Q |  |  |  |  |
| LightGBM, pooled | W+H+Q |  |  |  |  |

### Table E. Visits with personal history available (feature question)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W+H | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fedavg | W+H+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| personalized, shared model where no earlier label | W+H+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Logistic regression, pooled | W+H+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LightGBM, pooled | W+H+Q | 597 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none |  |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T |  |  |  |  |
| fedavg | W |  |  |  |  |
| personalized, shared model where no earlier label | W |  |  |  |  |
| fedavg | W+H |  |  |  |  |
| personalized, shared model where no earlier label | W+H |  |  |  |  |
| fedavg | W+Q |  |  |  |  |
| personalized, shared model where no earlier label | W+Q |  |  |  |  |
| fedavg | W+H+Q |  |  |  |  |
| personalized, shared model where no earlier label | W+H+Q |  |  |  |  |
| Logistic regression, pooled | W |  |  |  |  |
| LightGBM, pooled | W |  |  |  |  |
| Logistic regression, pooled | W+H |  |  |  |  |
| LightGBM, pooled | W+H |  |  |  |  |
| Logistic regression, pooled | W+Q |  |  |  |  |
| LightGBM, pooled | W+Q |  |  |  |  |
| Logistic regression, pooled | W+H+Q |  |  |  |  |
| LightGBM, pooled | W+H+Q |  |  |  |  |
