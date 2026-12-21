# Final internal evaluation on a previously evaluated partition: summary

Study: per-person federated learning for a newly elevated PHQ-9 score (PSYCHE-D). Run once on 2026-12-15 with `python ppn_final.py --final`, after the first author's explicit approval of the locked plan (`results/psyche_fl/per_person_newly/final_evaluation_lock/`). The supervisor has not reviewed the protocol.

**How to read this.** The 489 test participants were scored by earlier models of this project (the multilayer perceptron analyses), and one design choice of that earlier work was made after its test results had been seen. No model of the present study had scored them. Earlier use can introduce optimism. This evaluation is internal (same cohort, random participant split) and does not replace independent external validation. A PHQ-9 score of 10 or higher is a questionnaire result, not a diagnosis. Nothing was selected, tuned or changed after the results were seen, and no winner is selected.

## Counts actually found in the test partition
- Participants with a cohort row: 489; visits: 1097.
- Eligible visits (PHQ-9 < 10 at T): 776 from 389 participants; newly elevated: 109 (14.0%).
- Eligible visits with earlier labels known at T (primary comparison): 387 from 254 participants; newly elevated: 36. In all 387 of them the earlier labels were of one class.
- Eligible visits without earlier labels, where per-person fine-tuning falls back to the shared model: 389.

## Primary comparison (wearable inputs, 387 visits with earlier labels)
Per-person fine-tuning minus shared FedAvg, AUROC: **-0.062 (-0.166 to +0.039)**. The interval includes zero: a difference was not established. No equivalence is claimed (no margin was set).
Local only minus shared FedAvg, same visits: -0.109 (-0.237 to +0.024); not established.

| Model | Inputs | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Rule "current PHQ-9 >= 10" (negative for every visit by definition) | none | not defined | not defined | 0.000 | 1.000 | 0.907 | 0.500 |
| Current PHQ-9 score (questionnaire benchmark; ranking only) | PHQ-9 at T | 0.837 (0.768 to 0.899) | 0.343 | 0.778 | 0.692 | 0.700 | 0.735 |
| Shared FedAvg | W | 0.601 (0.499 to 0.696) | 0.164 | 0.572 | 0.568 | 0.568 | 0.570 |
| Per-person fine-tuning | W | 0.539 (0.440 to 0.637) | 0.168 | 0.294 | 0.772 | 0.728 | 0.533 |
| Local only | W | 0.491 (0.392 to 0.591) | 0.126 | 0.233 | 0.786 | 0.735 | 0.510 |
| Pooled logistic regression (benchmark) | W | 0.620 (0.504 to 0.725) | 0.153 | 0.556 | 0.687 | 0.674 | 0.621 |
| Pooled LightGBM (benchmark) | W | 0.589 (0.476 to 0.697) | 0.157 | 0.444 | 0.752 | 0.724 | 0.598 |
| Shared FedAvg | W+Q | 0.816 (0.761 to 0.865) | 0.256 | 0.633 | 0.783 | 0.769 | 0.708 |
| Per-person fine-tuning | W+Q | 0.652 (0.556 to 0.748) | 0.208 | 0.522 | 0.738 | 0.718 | 0.630 |
| Local only | W+Q | 0.501 (0.402 to 0.599) | 0.126 | 0.306 | 0.676 | 0.642 | 0.491 |
| Pooled logistic regression (benchmark) | W+Q | 0.830 (0.771 to 0.883) | 0.282 | 0.556 | 0.860 | 0.832 | 0.708 |
| Pooled LightGBM (benchmark) | W+Q | 0.866 (0.808 to 0.915) | 0.408 | 0.694 | 0.849 | 0.835 | 0.772 |

W: wearable step and sleep summaries; Q: PHQ-9 at T and one quarter earlier. Federated rows are means of 5 seeds; cuts were fixed on the internal holdout.
- The interval of shared FedAvg with wearable inputs reaches chance (lower bound 0.499); per-person fine-tuning and local only have intervals that include 0.5.
- The higher accuracy of per-person fine-tuning (+0.159 (+0.124 to +0.194)) comes from flagging fewer visits, with lower sensitivity; always predicting negative has a higher accuracy than every model.
- Secondary, with PHQ-9 inputs: per-person fine-tuning minus shared FedAvg -0.164 (-0.258 to -0.070) (W+Q) and -0.156 (-0.246 to -0.070) (W+H+Q); both intervals exclude zero, fine-tuning lower.
- Shared FedAvg minus the current PHQ-9 score, wearable inputs: -0.236 (-0.363 to -0.107); the questionnaire ranks better.
- Shared FedAvg minus pooled logistic regression, wearable inputs: -0.020 (-0.073 to +0.027).

## All eligible visits (separate analysis, 776 visits, 109 events; no local-only model exists here)
| Model | Inputs | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Rule "current PHQ-9 >= 10" (always negative) | none | not defined | not defined | 0.000 | 1.000 | 0.860 | 0.500 |
| Current PHQ-9 score (questionnaire benchmark; ranking only) | PHQ-9 at T | 0.806 (0.766 to 0.846) | 0.355 | 0.844 | 0.618 | 0.649 | 0.731 |
| Shared FedAvg | W | 0.615 (0.555 to 0.672) | 0.204 | 0.501 | 0.641 | 0.621 | 0.571 |
| Per-person fine-tuning; SHARED MODEL for the 389 visits without earlier labels | W | 0.604 (0.548 to 0.657) | 0.209 | 0.521 | 0.628 | 0.613 | 0.575 |
| Pooled logistic regression (benchmark) | W | 0.625 (0.564 to 0.684) | 0.210 | 0.514 | 0.667 | 0.646 | 0.590 |
| Pooled LightGBM (benchmark) | W | 0.604 (0.542 to 0.664) | 0.223 | 0.541 | 0.588 | 0.581 | 0.564 |
| Shared FedAvg | W+Q | 0.825 (0.786 to 0.860) | 0.371 | 0.866 | 0.651 | 0.681 | 0.758 |
| Per-person fine-tuning; SHARED MODEL where no earlier label | W+Q | 0.718 (0.666 to 0.764) | 0.290 | 0.692 | 0.647 | 0.653 | 0.669 |
| Pooled logistic regression (benchmark) | W+Q | 0.842 (0.807 to 0.874) | 0.393 | 0.853 | 0.688 | 0.711 | 0.771 |
| Pooled LightGBM (benchmark) | W+Q | 0.857 (0.822 to 0.890) | 0.453 | 0.798 | 0.760 | 0.765 | 0.779 |

- Fine-tuning with fallback minus shared FedAvg: -0.011 (-0.062 to +0.044) (W); -0.107 (-0.149 to -0.070) (W+Q).
- Feature question, shared FedAvg W+H minus W: -0.013 (-0.032 to +0.005); inputs relative to the person's own history did not improve the shared model.
- Shared FedAvg minus pooled logistic regression: -0.010 (-0.027 to +0.007) (W); -0.017 (-0.029 to -0.006) (W+Q; interval excludes zero, FedAvg slightly lower).
- Shared FedAvg minus the current PHQ-9 score: -0.191 (-0.263 to -0.119) (W); +0.019 (-0.013 to +0.051) (W+Q).

## Calibration, wearable inputs, original predictions
The current PHQ-9 score is not a probability and is not assessed.

Visits with earlier labels (387 visits, 36 events; Brier score of predicting the observed rate 0.0844; descriptive only, events are few):

| Model | Mean prediction | Brier (95% CI) | Intercept (95% CI) | Slope (95% CI) |
|---|---|---|---|---|
| Shared FedAvg | 0.090 | 0.0835 (0.0606 to 0.1065) | 0.03 (-0.37 to 0.35) | 0.56 (-0.09 to 1.20) |
| Per-person fine-tuning | 0.079 | 0.0833 (0.0594 to 0.1078) | 0.18 (-0.23 to 0.50) | 0.55 (-0.44 to 1.28) |
| Local only | 0.037 | 0.0960 (0.0674 to 0.1246) | 1.64 (1.04 to 2.10) | not estimable |
| Logistic regression, pooled | 0.118 | 0.0838 (0.0625 to 0.1056) | -0.27 (-0.67 to 0.03) | 0.98 (-0.07 to 1.96) |
| LightGBM, pooled | 0.116 | 0.0838 (0.0624 to 0.1053) | -0.25 (-0.65 to 0.05) | 0.86 (-0.03 to 1.68) |

All eligible visits (776 visits, 109 events; reference Brier 0.1207):

| Model | Mean prediction | Brier (95% CI) | Intercept (95% CI) | Slope (95% CI) |
|---|---|---|---|---|
| Shared FedAvg | 0.102 | 0.1205 (0.1013 to 0.1426) | 0.39 (0.15 to 0.62) | 0.49 (0.23 to 0.78) |
| Per-person fine-tuning; shared model where no earlier label | 0.087 | 0.1216 (0.1014 to 0.1448) | 0.55 (0.33 to 0.76) | 0.85 (0.37 to 1.37) |
| Logistic regression, pooled | 0.122 | 0.1184 (0.0999 to 0.1398) | 0.17 (-0.05 to 0.39) | 1.09 (0.54 to 1.68) |
| LightGBM, pooled | 0.122 | 0.1182 (0.0997 to 0.1394) | 0.17 (-0.06 to 0.39) | 0.88 (0.41 to 1.37) |

Shared FedAvg predictions are too extreme (slope below 1) and too low on average in all visits; Brier scores are close to the reference of the observed rate, so the wearable models add little beyond the base rate. Results after the recalibration frozen from the internal holdout are reported separately in `CALIBRATION_TABLES.md`.

## Comparison with the development evaluation (for context; different participants)
Primary difference: development -0.091 (-0.212 to +0.022) in 368 visits with 29 events; final -0.062 (-0.166 to +0.039) in 387 visits with 36 events. Same direction, both inconclusive. Shared FedAvg, wearable inputs, matched visits: development 0.648; final 0.601.

## Checks and issues
- No participant shared with fitting, holdout or reference. 29,619 wearable window values recomputed from months up to T equal the stored inputs; history inputs unchanged when later months are blanked; every adaptation label belongs to the same participant with its outcome observed by T. The outcome at T + 3 was used only as the evaluation label.
- All 40 regenerated jobs equal the saved development predictions (largest difference 0.0); 196 cuts equal the stored cuts; benchmark settings equal the development settings.
- Unexpected issues: none. The run completed in 49 minutes without error and was not repeated.
- Limits: weights were regenerated, not loaded (none had been saved); the learning-rate grid was kept although the shared model was selected at its upper edge; the code is uncommitted (checksums in `LOCK.json`); approval by the first author only.

## Files
`results.json` (all numbers), `RESULTS_TABLES.md` (all input sets, visit kinds, threshold and fixed-share results), `BASELINES_MATCHED.md`, `CALIBRATION_TABLES.md`, `calibration.json`, `calibration_matched.png`, `calibration_all.png`, `REPRODUCIBILITY_LOG.json`. Participant-level predictions: `research_datasets/psyche_fl/per_person_final/` (git-ignored). Manuscript v35 was not changed.
