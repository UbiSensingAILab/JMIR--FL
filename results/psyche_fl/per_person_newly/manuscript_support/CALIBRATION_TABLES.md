# Calibration tables, per-person study (development evaluation in the validation participants of the earlier split (used before); not a final evaluation)

Source of every number: saved predictions of the run of 2026-12-14 (results/psyche_fl/per_person_newly/run_logs.json; job ids <inputs>_lr<rate>_s<seed>); file `results/psyche_fl/per_person_newly/manuscript_support/calibration.json`, written by `scripts/psyche_fl/ppn_support.py`.
Federated values are means of 5 seeds; pooled benchmarks have one fit. Intervals: 2000 resamples of whole participants. Intercept: 0 is ideal (negative = predictions too high on average). Slope: 1 is ideal (below 1 = predictions too extreme).
The PHQ-9 score at T is a ranking, not a probability; no calibration measure is computed for it.
Matched visits hold 29 events; calibration slopes and curves from so few events are unstable and are shown for description only.

## Validation visits with earlier labels (matched): original predictions

368 visits, 243 participants, 29 events (observed rate 0.079). Brier score of always predicting the observed rate: 0.0726.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.089 | 0.0716 (0.0501 to 0.0937) | -0.14 (-0.58 to 0.22) | 0.85 (0.22 to 1.58) |
| Per-person fine-tuning | W | 0.081 | 0.0694 (0.0475 to 0.0928) | -0.02 (-0.46 to 0.32) | 0.93 (-0.10 to 1.62) |
| Local only | W | 0.047 | 0.0850 (0.0577 to 0.1149) | 1.14 (0.15 to 1.73) | not estimable |
| Logistic regression, pooled | W | 0.116 | 0.0723 (0.0524 to 0.0928) | -0.43 (-0.88 to -0.09) | 1.32 (0.33 to 2.49) |
| LightGBM, pooled | W | 0.112 | 0.0723 (0.0522 to 0.0930) | -0.40 (-0.84 to -0.05) | 1.14 (0.32 to 2.00) |
| Shared FedAvg | W+Q | 0.078 | 0.0662 (0.0478 to 0.0863) | 0.01 (-0.47 to 0.41) | 0.69 (0.46 to 0.99) |
| Per-person fine-tuning | W+Q | 0.074 | 0.0684 (0.0465 to 0.0920) | 0.07 (-0.37 to 0.42) | 0.98 (0.30 to 1.54) |
| Local only | W+Q | 0.047 | 0.0853 (0.0578 to 0.1152) | 1.13 (0.14 to 1.73) | not estimable |
| Logistic regression, pooled | W+Q | 0.089 | 0.0652 (0.0466 to 0.0848) | -0.14 (-0.59 to 0.21) | 1.11 (0.75 to 1.61) |
| LightGBM, pooled | W+Q | 0.089 | 0.0649 (0.0457 to 0.0852) | -0.15 (-0.58 to 0.20) | 1.20 (0.82 to 1.67) |

## Validation visits with earlier labels (matched): after recalibration fitted on the internal holdout only (309 visits, 35 events) and frozen; SEPARATE from the original predictions

368 visits, 243 participants, 29 events (observed rate 0.079). Brier score of always predicting the observed rate: 0.0726.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.111 | 0.0724 (0.0521 to 0.0932) | -0.39 (-0.82 to -0.04) | 0.93 (0.24 to 1.70) |
| Per-person fine-tuning | W | 0.108 | 0.0705 (0.0497 to 0.0930) | -0.36 (-0.81 to -0.01) | 0.80 (-0.08 to 1.40) |
| Local only | W | 0.047 | 0.0850 (0.0577 to 0.1149) | 1.14 (0.15 to 1.73) | not estimable |
| Logistic regression, pooled | W | 0.110 | 0.0726 (0.0523 to 0.0935) | -0.38 (-0.83 to -0.03) | 0.86 (0.21 to 1.62) |
| LightGBM, pooled | W | 0.110 | 0.0723 (0.0521 to 0.0930) | -0.37 (-0.82 to -0.03) | 1.02 (0.29 to 1.78) |
| Shared FedAvg | W+Q | 0.101 | 0.0663 (0.0490 to 0.0850) | -0.31 (-0.77 to 0.05) | 0.93 (0.63 to 1.34) |
| Per-person fine-tuning | W+Q | 0.107 | 0.0701 (0.0496 to 0.0926) | -0.37 (-0.82 to -0.01) | 0.78 (0.25 to 1.24) |
| Local only | W+Q | 0.047 | 0.0853 (0.0578 to 0.1152) | 1.13 (0.14 to 1.73) | not estimable |
| Logistic regression, pooled | W+Q | 0.096 | 0.0663 (0.0479 to 0.0855) | -0.26 (-0.72 to 0.11) | 0.92 (0.62 to 1.34) |
| LightGBM, pooled | W+Q | 0.093 | 0.0652 (0.0464 to 0.0856) | -0.20 (-0.65 to 0.16) | 1.00 (0.68 to 1.39) |

## All eligible validation visits: original predictions

729 visits, 361 participants, 94 events (observed rate 0.129). Brier score of always predicting the observed rate: 0.1123.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.097 | 0.1118 (0.0929 to 0.1322) | 0.34 (0.09 to 0.58) | 0.55 (0.27 to 0.83) |
| Per-person fine-tuning; shared model where no earlier label | W | 0.087 | 0.1110 (0.0915 to 0.1322) | 0.45 (0.23 to 0.66) | 1.04 (0.51 to 1.57) |
| Logistic regression, pooled | W | 0.119 | 0.1106 (0.0922 to 0.1303) | 0.10 (-0.14 to 0.32) | 1.05 (0.51 to 1.64) |
| LightGBM, pooled | W | 0.117 | 0.1102 (0.0920 to 0.1294) | 0.12 (-0.12 to 0.33) | 0.97 (0.45 to 1.48) |
| Shared FedAvg | W+Q | 0.109 | 0.0943 (0.0786 to 0.1117) | 0.25 (-0.01 to 0.52) | 0.77 (0.62 to 0.96) |
| Per-person fine-tuning; shared model where no earlier label | W+Q | 0.084 | 0.1077 (0.0888 to 0.1280) | 0.49 (0.28 to 0.70) | 1.47 (1.07 to 2.01) |
| Logistic regression, pooled | W+Q | 0.119 | 0.0927 (0.0774 to 0.1094) | 0.11 (-0.13 to 0.33) | 1.18 (0.95 to 1.45) |
| LightGBM, pooled | W+Q | 0.122 | 0.0901 (0.0750 to 0.1069) | 0.08 (-0.15 to 0.29) | 1.34 (1.11 to 1.61) |

## All eligible validation visits: after recalibration fitted on the internal holdout only (627 visits, 88 events) and frozen; SEPARATE from the original predictions

729 visits, 361 participants, 94 events (observed rate 0.129). Brier score of always predicting the observed rate: 0.1123.

| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |
|---|---|---|---|---|---|
| Shared FedAvg | W | 0.137 | 0.1102 (0.0930 to 0.1286) | -0.07 (-0.31 to 0.15) | 0.84 (0.41 to 1.27) |
| Per-person fine-tuning; shared model where no earlier label | W | 0.138 | 0.1090 (0.0921 to 0.1277) | -0.08 (-0.30 to 0.13) | 1.08 (0.53 to 1.62) |
| Logistic regression, pooled | W | 0.136 | 0.1118 (0.0944 to 0.1303) | -0.07 (-0.31 to 0.16) | 0.69 (0.33 to 1.07) |
| LightGBM, pooled | W | 0.135 | 0.1113 (0.0938 to 0.1295) | -0.05 (-0.30 to 0.17) | 0.69 (0.32 to 1.05) |
| Shared FedAvg | W+Q | 0.130 | 0.0933 (0.0788 to 0.1092) | -0.01 (-0.24 to 0.22) | 1.13 (0.91 to 1.40) |
| Per-person fine-tuning; shared model where no earlier label | W+Q | 0.135 | 0.1037 (0.0876 to 0.1214) | -0.06 (-0.28 to 0.15) | 1.11 (0.81 to 1.52) |
| Logistic regression, pooled | W+Q | 0.126 | 0.0923 (0.0771 to 0.1088) | 0.03 (-0.21 to 0.26) | 1.15 (0.92 to 1.41) |
| LightGBM, pooled | W+Q | 0.124 | 0.0892 (0.0743 to 0.1059) | 0.06 (-0.17 to 0.28) | 1.17 (0.97 to 1.41) |

Plots: `calibration_matched.png` (5 groups) and `calibration_all.png` (10 groups), wearable inputs, original predictions.
