# Calibration tables, per-person study (Final internal evaluation on a previously evaluated partition. Earlier models of this project were scored on these participants, which can introduce optimism; this does not replace independent external validation.)

Source of every number: saved predictions of the regenerated selected jobs (research_datasets/psyche_fl/per_person_final/runs); file `calibration.json` in this folder, written by `scripts/psyche_fl/ppn_support.py`.
Federated values are means of 5 seeds; pooled benchmarks have one fit. Intervals: 2000 resamples of whole participants. Intercept: 0 is ideal (negative = predictions too high on average). Slope: 1 is ideal (below 1 = predictions too extreme).
The PHQ-9 score at T is a ranking, not a probability; no calibration measure is computed for it.
Visits with earlier labels hold few events; calibration slopes and curves from so few events are unstable and are shown for description only.

## Evaluation visits with earlier labels (matched): original predictions

387 visits, 254 participants, 36 events (observed rate 0.093). Brier score of always predicting the observed rate: 0.0844.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.090 | 0.0835 (0.0606 to 0.1065) | 0.03 (-0.37 to 0.35) | 0.56 (-0.09 to 1.20) |
| Per-person fine-tuning | W | 0.079 | 0.0833 (0.0594 to 0.1078) | 0.18 (-0.23 to 0.50) | 0.55 (-0.44 to 1.28) |
| Local only | W | 0.037 | 0.0960 (0.0674 to 0.1246) | 1.64 (1.04 to 2.10) | not estimable |
| Logistic regression, pooled | W | 0.118 | 0.0838 (0.0625 to 0.1056) | -0.27 (-0.67 to 0.03) | 0.98 (-0.07 to 1.96) |
| LightGBM, pooled | W | 0.116 | 0.0838 (0.0624 to 0.1053) | -0.25 (-0.65 to 0.05) | 0.86 (-0.03 to 1.68) |
| Shared FedAvg | W+Q | 0.079 | 0.0780 (0.0577 to 0.0983) | 0.24 (-0.22 to 0.63) | 0.70 (0.53 to 0.92) |
| Per-person fine-tuning | W+Q | 0.073 | 0.0820 (0.0582 to 0.1062) | 0.28 (-0.12 to 0.59) | 0.95 (0.35 to 1.60) |
| Local only | W+Q | 0.037 | 0.0959 (0.0673 to 0.1245) | 1.63 (1.02 to 2.07) | not estimable |
| Logistic regression, pooled | W+Q | 0.090 | 0.0748 (0.0556 to 0.0941) | 0.04 (-0.37 to 0.37) | 1.16 (0.86 to 1.57) |
| LightGBM, pooled | W+Q | 0.090 | 0.0687 (0.0503 to 0.0873) | 0.04 (-0.33 to 0.35) | 1.61 (1.19 to 2.19) |

## Evaluation visits with earlier labels (matched): after recalibration fitted on the internal holdout only (309 visits, 35 events) and frozen; SEPARATE from the original predictions

387 visits, 254 participants, 36 events (observed rate 0.093). Brier score of always predicting the observed rate: 0.0844.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.113 | 0.0840 (0.0626 to 0.1059) | -0.22 (-0.63 to 0.09) | 0.61 (-0.09 to 1.29) |
| Per-person fine-tuning | W | 0.106 | 0.0840 (0.0620 to 0.1066) | -0.15 (-0.56 to 0.16) | 0.48 (-0.38 to 1.11) |
| Local only | W | 0.037 | 0.0960 (0.0674 to 0.1246) | 1.64 (1.04 to 2.10) | not estimable |
| Logistic regression, pooled | W | 0.113 | 0.0843 (0.0630 to 0.1059) | -0.23 (-0.63 to 0.08) | 0.63 (-0.05 to 1.27) |
| LightGBM, pooled | W | 0.114 | 0.0838 (0.0623 to 0.1053) | -0.23 (-0.63 to 0.08) | 0.76 (-0.03 to 1.49) |
| Shared FedAvg | W+Q | 0.101 | 0.0765 (0.0578 to 0.0950) | -0.11 (-0.52 to 0.24) | 0.95 (0.71 to 1.25) |
| Per-person fine-tuning | W+Q | 0.104 | 0.0822 (0.0606 to 0.1043) | -0.14 (-0.54 to 0.18) | 0.76 (0.28 to 1.29) |
| Local only | W+Q | 0.037 | 0.0959 (0.0673 to 0.1245) | 1.63 (1.02 to 2.07) | not estimable |
| Logistic regression, pooled | W+Q | 0.098 | 0.0755 (0.0569 to 0.0945) | -0.07 (-0.49 to 0.29) | 0.96 (0.72 to 1.30) |
| LightGBM, pooled | W+Q | 0.094 | 0.0670 (0.0494 to 0.0850) | -0.01 (-0.40 to 0.31) | 1.34 (1.00 to 1.82) |

## All eligible evaluation visits: original predictions

776 visits, 389 participants, 109 events (observed rate 0.140). Brier score of always predicting the observed rate: 0.1207.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.102 | 0.1205 (0.1013 to 0.1426) | 0.39 (0.15 to 0.62) | 0.49 (0.23 to 0.78) |
| Per-person fine-tuning; shared model where no earlier label | W | 0.087 | 0.1216 (0.1014 to 0.1448) | 0.55 (0.33 to 0.76) | 0.85 (0.37 to 1.37) |
| Logistic regression, pooled | W | 0.122 | 0.1184 (0.0999 to 0.1398) | 0.17 (-0.05 to 0.39) | 1.09 (0.54 to 1.68) |
| LightGBM, pooled | W | 0.122 | 0.1182 (0.0997 to 0.1394) | 0.17 (-0.06 to 0.39) | 0.88 (0.41 to 1.37) |
| Shared FedAvg | W+Q | 0.121 | 0.1022 (0.0865 to 0.1201) | 0.23 (-0.00 to 0.47) | 0.78 (0.65 to 0.94) |
| Per-person fine-tuning; shared model where no earlier label | W+Q | 0.086 | 0.1180 (0.0982 to 0.1408) | 0.58 (0.37 to 0.79) | 1.44 (1.01 to 1.98) |
| Logistic regression, pooled | W+Q | 0.133 | 0.1003 (0.0844 to 0.1183) | 0.08 (-0.14 to 0.30) | 1.10 (0.91 to 1.33) |
| LightGBM, pooled | W+Q | 0.134 | 0.0951 (0.0798 to 0.1123) | 0.07 (-0.14 to 0.28) | 1.30 (1.09 to 1.55) |

## All eligible evaluation visits: after recalibration fitted on the internal holdout only (627 visits, 88 events) and frozen; SEPARATE from the original predictions

776 visits, 389 participants, 109 events (observed rate 0.140). Brier score of always predicting the observed rate: 0.1207.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.141 | 0.1185 (0.1010 to 0.1386) | -0.01 (-0.23 to 0.22) | 0.77 (0.36 to 1.21) |
| Per-person fine-tuning; shared model where no earlier label | W | 0.138 | 0.1188 (0.1012 to 0.1392) | 0.02 (-0.20 to 0.23) | 0.90 (0.40 to 1.45) |
| Logistic regression, pooled | W | 0.142 | 0.1186 (0.1009 to 0.1389) | -0.01 (-0.24 to 0.22) | 0.71 (0.35 to 1.10) |
| LightGBM, pooled | W | 0.143 | 0.1188 (0.1012 to 0.1387) | -0.02 (-0.25 to 0.20) | 0.63 (0.29 to 0.98) |
| Shared FedAvg | W+Q | 0.141 | 0.1006 (0.0860 to 0.1170) | -0.01 (-0.23 to 0.21) | 1.14 (0.95 to 1.37) |
| Per-person fine-tuning; shared model where no earlier label | W+Q | 0.138 | 0.1130 (0.0963 to 0.1323) | 0.02 (-0.19 to 0.23) | 1.09 (0.77 to 1.49) |
| Logistic regression, pooled | W+Q | 0.141 | 0.1001 (0.0844 to 0.1177) | -0.00 (-0.22 to 0.22) | 1.07 (0.89 to 1.30) |
| LightGBM, pooled | W+Q | 0.137 | 0.0944 (0.0792 to 0.1115) | 0.03 (-0.18 to 0.25) | 1.13 (0.96 to 1.35) |

Plots: `calibration_matched.png` (5 groups) and `calibration_all.png` (10 groups), wearable inputs, original predictions.
