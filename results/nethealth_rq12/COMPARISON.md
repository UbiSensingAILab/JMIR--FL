# RQ1 and RQ2: PSYCHE-D v37, the BCS70 repeat and the NetHealth repeat, side by side

The three columns are different prediction tasks. The table compares the pattern of findings, not the size of the scores, and it is not an external validation: no model was transferred.

| | PSYCHE-D (v37) | BCS70 | NetHealth (this analysis) | NetHealth direction agrees with PSYCHE-D |
|---|---|---|---|---|
| Source | `results/psyche_fl/autogluon_primary/results.json`; `early_awareness/baselines/results.json` | `results/bcs70_rq12/results.json` | `results/nethealth_rq12/results.json` | |
| Questionnaire | PHQ-9, elevated = 10 or higher | Malaise Inventory, elevated = 4 or higher | CES-D, elevated = 16 or higher | |
| Prediction horizon | 3 months | about 5 years | about 1 year (median 372 days) | |
| Validation sample | 1073 assessments from 487 participants | 773 participants, one assessment each | 117 assessments from 59 participants | |
| Events (rate) | 334 (31.1%) | 116 (15.0%) | 33 (28.2%) | |
| Clients | 5 random simulated groups | 5 random simulated groups | 5 random simulated groups | |
| Wearable inputs | 111 Fitbit step and sleep summaries, 3 months | 15 activPAL summaries, up to 7 days, no sleep | 51 Fitbit activity, heart rate and sleep summaries, 3 months | |
| Context inputs | 39 items | 28 items | 29 items | |
| Questionnaire inputs | 4 (score and category at T, previous score) | 1 (Malaise total at 46) | 4 (score and category at T, previous score) | |
| **RQ1, FedAvg AUROC** | | | | |
| W alone | 0.682 (0.637 to 0.725) | 0.576 (0.520 to 0.632) | 0.726 (0.592 to 0.841) | yes (above chance: yes / yes) |
| C alone | 0.762 (0.721 to 0.801) | 0.754 (0.707 to 0.798) | 0.773 (0.661 to 0.862) | yes (above chance: yes / yes) |
| Q alone | 0.904 (0.881 to 0.924) | 0.863 (0.827 to 0.896) | 0.789 (0.654 to 0.889) | yes (above chance: yes / yes) |
| Order of the sources | Q > C > W | Q > C > W | Q > C > W | yes |
| **RQ1, FedAvg AUPRC** | | | | |
| W alone | 0.472 (0.414 to 0.540) | 0.214 (0.168 to 0.282) | 0.535 (0.350 to 0.724) | not rated |
| C alone | 0.596 (0.525 to 0.665) | 0.399 (0.318 to 0.491) | 0.572 (0.370 to 0.752) | not rated |
| Q alone | 0.803 (0.751 to 0.849) | 0.553 (0.462 to 0.638) | 0.698 (0.485 to 0.846) | not rated |
| **RQ1, pooled logistic regression AUROC** | | | | |
| W alone | 0.686 (0.640 to 0.731) | 0.580 (0.518 to 0.638) | 0.758 (0.619 to 0.872) | |
| C alone | 0.759 (0.716 to 0.800) | 0.762 (0.712 to 0.808) | 0.716 (0.587 to 0.828) | |
| Q alone | 0.903 (0.880 to 0.923) | 0.863 (0.827 to 0.896) | 0.788 (0.659 to 0.887) | |
| Unprocessed questionnaire score, no model | 0.880 (0.854 to 0.904) | 0.863 (0.827 to 0.896) | 0.745 (0.594 to 0.863) | |
| **RQ2, FedAvg, paired change in AUROC after adding W** | | | | |
| W+C minus C | -0.021 (-0.049 to 0.007) | -0.009 (-0.028 to 0.009) | 0.006 (-0.082 to 0.084) | yes (interval: includes zero / includes zero) |
| W+Q minus Q | -0.011 (-0.018 to -0.003) | -0.006 (-0.018 to 0.005) | -0.038 (-0.105 to 0.026) | yes (interval: below zero / includes zero) |
| W+C+Q minus C+Q | -0.012 (-0.018 to -0.005) | -0.001 (-0.010 to 0.009) | -0.055 (-0.111 to -0.003) | yes (interval: below zero / below zero) |
| **RQ2, FedAvg, paired change in AUPRC after adding W** | | | | |
| W+C minus C | -0.009 (-0.045 to 0.028) | -0.017 (-0.045 to 0.008) | 0.056 (-0.057 to 0.162) | yes (interval: includes zero / includes zero) |
| W+Q minus Q | -0.013 (-0.028 to 0.002) | 0.016 (-0.022 to 0.056) | -0.098 (-0.204 to 0.032) | yes (interval: includes zero / includes zero) |
| W+C+Q minus C+Q | -0.019 (-0.033 to -0.006) | -0.009 (-0.034 to 0.018) | -0.093 (-0.167 to -0.002) | yes (interval: below zero / below zero) |

Agreement rule (PROTOCOL.md): RQ1, both or neither interval above 0.5; RQ2, both or neither interval above zero (no gain from adding W).
FedAvg values are means of 5 seeds at the learning rate and round selected in the internal holdout; intervals are from 2,000 bootstrap resamples of whole participants.
NetHealth has 59 validation participants and 33 events, so its intervals are wide; an interval that includes zero or 0.5 does not show that there is no difference.
