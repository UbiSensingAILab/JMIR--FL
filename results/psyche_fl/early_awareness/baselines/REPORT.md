# Baselines and reanalysis of the wearable additions (protocol A1, A2, E2)

Status: PRELIMINARY: validation cohort (development, reused), run before the protocol sign-off; not a final test result.
Fitted on the fitting participants, settings chosen on the internal holdout, scored once on the validation participants. Test participants are not in the data file.
95% CIs: 2000 draws of whole validation participants, the same draws for every row of an outcome. Reproduce: `cd scripts/psyche_fl && python ea_baselines.py`; every value is in `results.json` under the keys named in its `provenance`.

## Outcome: PHQ-9 >= 10 at T+3, all assessments

Validation: 487 participants, 1073 assessments, 334 positive (prevalence 0.311).

### AUROC (95% CI) and AUPRC

| Model | W | C | Q | W+C | W+Q | C+Q | W+C+Q |
|---|---|---|---|---|---|---|---|
| raw PHQ-9 at T (no model) | | | 0.880 (0.854 to 0.904); AUPRC 0.757 | | | | |
| logistic regression | 0.686 (0.640 to 0.731); AUPRC 0.475 | 0.759 (0.716 to 0.800); AUPRC 0.598 | 0.903 (0.880 to 0.923); AUPRC 0.803 | 0.744 (0.698 to 0.788); AUPRC 0.591 | 0.896 (0.873 to 0.917); AUPRC 0.798 | 0.900 (0.877 to 0.920); AUPRC 0.802 | 0.893 (0.870 to 0.914); AUPRC 0.795 |
| LightGBM | 0.672 (0.626 to 0.714); AUPRC 0.467 | 0.743 (0.700 to 0.785); AUPRC 0.585 | 0.901 (0.878 to 0.921); AUPRC 0.800 | 0.748 (0.705 to 0.787); AUPRC 0.589 | 0.897 (0.874 to 0.918); AUPRC 0.794 | 0.900 (0.877 to 0.920); AUPRC 0.799 | 0.900 (0.877 to 0.920); AUPRC 0.799 |
| AutoGluon network, pooled | 0.684 (0.639 to 0.727); AUPRC 0.474 | 0.764 (0.723 to 0.802); AUPRC 0.597 | 0.905 (0.881 to 0.924); AUPRC 0.802 | 0.744 (0.701 to 0.787); AUPRC 0.582 | 0.890 (0.865 to 0.911); AUPRC 0.782 | 0.900 (0.878 to 0.920); AUPRC 0.804 | 0.886 (0.863 to 0.907); AUPRC 0.777 |
| MLP 32-16, pooled | 0.684 (0.639 to 0.726); AUPRC 0.475 | 0.763 (0.723 to 0.801); AUPRC 0.591 | 0.904 (0.880 to 0.924); AUPRC 0.799 | 0.743 (0.699 to 0.786); AUPRC 0.591 | 0.893 (0.869 to 0.914); AUPRC 0.792 | 0.900 (0.877 to 0.919); AUPRC 0.800 | 0.889 (0.866 to 0.910); AUPRC 0.784 |
| AutoGluon network, FedAvg | 0.682 (0.637 to 0.725); AUPRC 0.472 | 0.762 (0.721 to 0.801); AUPRC 0.596 | 0.904 (0.881 to 0.924); AUPRC 0.803 | 0.741 (0.697 to 0.784); AUPRC 0.587 | 0.894 (0.870 to 0.915); AUPRC 0.790 | 0.899 (0.876 to 0.919); AUPRC 0.801 | 0.887 (0.863 to 0.908); AUPRC 0.782 |
| AutoGluon network, DCFed (hard 0.5) | 0.659 (0.619 to 0.697); AUPRC 0.452 | 0.738 (0.699 to 0.776); AUPRC 0.558 | 0.902 (0.879 to 0.922); AUPRC 0.797 | 0.723 (0.681 to 0.763); AUPRC 0.557 | 0.870 (0.845 to 0.891); AUPRC 0.750 | 0.880 (0.856 to 0.902); AUPRC 0.769 | 0.857 (0.832 to 0.880); AUPRC 0.736 |

### Change in AUROC when wearable inputs are added

Equivalent = 90% CI inside -0.02 to +0.02. Improves = lower limit of the 90% CI above 0. Lower = 95% CI entirely below 0. Secondary, not adjusted for multiplicity.

| Model | Comparison | Change (95% CI) | 90% CI | Equivalent within 0.02 | Improves | Lower |
|---|---|---|---|---|---|---|
| logistic regression | W+C minus C | -0.015 (-0.042 to +0.011) | -0.037 to +0.007 | no | no | no |
| logistic regression | W+Q minus Q | -0.007 (-0.014 to +0.000) | -0.013 to -0.001 | yes | no | no |
| logistic regression | W+C+Q minus C+Q | -0.007 (-0.012 to -0.001) | -0.011 to -0.002 | yes | no | yes |
| LightGBM | W+C minus C | +0.005 (-0.009 to +0.018) | -0.007 to +0.016 | yes | no | no |
| LightGBM | W+Q minus Q | -0.004 (-0.007 to -0.000) | -0.006 to -0.001 | yes | no | yes |
| LightGBM | W+C+Q minus C+Q | -0.000 (-0.003 to +0.002) | -0.003 to +0.002 | yes | no | no |
| AutoGluon network, pooled | W+C minus C | -0.019 (-0.043 to +0.004) | -0.039 to +0.001 | no | no | no |
| AutoGluon network, pooled | W+Q minus Q | -0.015 (-0.022 to -0.007) | -0.021 to -0.009 | no | no | yes |
| AutoGluon network, pooled | W+C+Q minus C+Q | -0.014 (-0.021 to -0.008) | -0.020 to -0.009 | yes | no | yes |
| MLP 32-16, pooled | W+C minus C | -0.020 (-0.048 to +0.007) | -0.042 to +0.004 | no | no | no |
| MLP 32-16, pooled | W+Q minus Q | -0.011 (-0.018 to -0.004) | -0.017 to -0.004 | yes | no | yes |
| MLP 32-16, pooled | W+C+Q minus C+Q | -0.011 (-0.017 to -0.004) | -0.016 to -0.005 | yes | no | yes |
| AutoGluon network, FedAvg | W+C minus C | -0.021 (-0.049 to +0.007) | -0.043 to +0.002 | no | no | no |
| AutoGluon network, FedAvg | W+Q minus Q | -0.011 (-0.018 to -0.003) | -0.016 to -0.004 | yes | no | yes |
| AutoGluon network, FedAvg | W+C+Q minus C+Q | -0.012 (-0.018 to -0.005) | -0.017 to -0.007 | yes | no | yes |
| AutoGluon network, DCFed (hard 0.5) | W+C minus C | -0.016 (-0.036 to +0.006) | -0.033 to +0.003 | no | no | no |
| AutoGluon network, DCFed (hard 0.5) | W+Q minus Q | -0.033 (-0.042 to -0.023) | -0.041 to -0.025 | no | no | yes |
| AutoGluon network, DCFed (hard 0.5) | W+C+Q minus C+Q | -0.023 (-0.032 to -0.015) | -0.031 to -0.016 | no | no | yes |

### Selected settings (internal holdout)

- logistic regression: W: C 0.00031622776601683794, grid_extensions 0, at_edge_after_extension False; C: C 0.01, grid_extensions 0, at_edge_after_extension False; Q: C 3.1622776601683795, grid_extensions 0, at_edge_after_extension False; W+C: C 0.00031622776601683794, grid_extensions 0, at_edge_after_extension False; W+Q: C 0.0031622776601683794, grid_extensions 0, at_edge_after_extension False; C+Q: C 100.0, grid_extensions 1, at_edge_after_extension False; W+C+Q: C 0.01, grid_extensions 0, at_edge_after_extension False
- LightGBM: W: num_leaves 4, min_child_samples 50, trees_at_limit False; C: num_leaves 8, min_child_samples 50, trees_at_limit False; Q: num_leaves 8, min_child_samples 20, trees_at_limit False; W+C: num_leaves 4, min_child_samples 50, trees_at_limit False; W+Q: num_leaves 8, min_child_samples 20, trees_at_limit False; C+Q: num_leaves 8, min_child_samples 50, trees_at_limit False; W+C+Q: num_leaves 4, min_child_samples 50, trees_at_limit False
- AutoGluon network, pooled: W: lr 0.0001; C: lr 0.0001; Q: lr 0.0001; W+C: lr 0.0001; W+Q: lr 0.001; C+Q: lr 0.001; W+C+Q: lr 0.001
- MLP 32-16, pooled: W: lr 0.0003; C: lr 0.01; Q: lr 0.0003; W+C: lr 0.0001; W+Q: lr 0.0003; C+Q: lr 0.001; W+C+Q: lr 0.0003
- AutoGluon network, FedAvg: W: lr 0.001; C: lr 0.0003; Q: lr 0.01; W+C: lr 0.0003; W+Q: lr 0.01; C+Q: lr 0.01; W+C+Q: lr 0.01
- AutoGluon network, DCFed (hard 0.5): W: lr 0.0001; C: lr 0.0001; Q: lr 0.0001; W+C: lr 0.0001; W+Q: lr 0.0001; C+Q: lr 0.0001; W+C+Q: lr 0.0001

## Outcome: PHQ-9 >= 10 at T+3 among assessments with PHQ-9 < 10 at T

Validation: 361 participants, 729 assessments, 94 positive (prevalence 0.129).

### AUROC (95% CI) and AUPRC

| Model | W | C | Q | W+C | W+Q | C+Q | W+C+Q |
|---|---|---|---|---|---|---|---|
| raw PHQ-9 at T (no model) | | | 0.795 (0.750 to 0.839); AUPRC 0.302 | | | | |
| logistic regression | 0.635 (0.568 to 0.697); AUPRC 0.194 | 0.756 (0.705 to 0.807); AUPRC 0.296 | 0.854 (0.812 to 0.892); AUPRC 0.468 | 0.717 (0.659 to 0.775); AUPRC 0.280 | 0.840 (0.799 to 0.878); AUPRC 0.413 | 0.850 (0.808 to 0.887); AUPRC 0.497 | 0.835 (0.794 to 0.875); AUPRC 0.452 |
| LightGBM | 0.637 (0.577 to 0.698); AUPRC 0.200 | 0.744 (0.690 to 0.798); AUPRC 0.321 | 0.849 (0.808 to 0.885); AUPRC 0.422 | 0.717 (0.661 to 0.773); AUPRC 0.297 | 0.845 (0.802 to 0.883); AUPRC 0.443 | 0.851 (0.810 to 0.888); AUPRC 0.448 | 0.845 (0.803 to 0.884); AUPRC 0.450 |

### Change in AUROC when wearable inputs are added

Equivalent = 90% CI inside -0.02 to +0.02. Improves = lower limit of the 90% CI above 0. Lower = 95% CI entirely below 0. Secondary, not adjusted for multiplicity.

| Model | Comparison | Change (95% CI) | 90% CI | Equivalent within 0.02 | Improves | Lower |
|---|---|---|---|---|---|---|
| logistic regression | W+C minus C | -0.040 (-0.075 to -0.004) | -0.070 to -0.009 | no | no | yes |
| logistic regression | W+Q minus Q | -0.014 (-0.035 to +0.006) | -0.032 to +0.003 | no | no | no |
| logistic regression | W+C+Q minus C+Q | -0.015 (-0.032 to +0.001) | -0.030 to -0.001 | no | no | no |
| LightGBM | W+C minus C | -0.027 (-0.058 to +0.003) | -0.053 to -0.003 | no | no | no |
| LightGBM | W+Q minus Q | -0.004 (-0.011 to +0.003) | -0.010 to +0.001 | yes | no | no |
| LightGBM | W+C+Q minus C+Q | -0.005 (-0.010 to -0.000) | -0.009 to -0.001 | yes | no | yes |

### Selected settings (internal holdout)

- logistic regression: W: C 0.00031622776601683794, grid_extensions 0, at_edge_after_extension False; C: C 0.0031622776601683794, grid_extensions 0, at_edge_after_extension False; Q: C 0.1, grid_extensions 0, at_edge_after_extension False; W+C: C 0.00031622776601683794, grid_extensions 0, at_edge_after_extension False; W+Q: C 0.01, grid_extensions 0, at_edge_after_extension False; C+Q: C 0.03162277660168379, grid_extensions 0, at_edge_after_extension False; W+C+Q: C 0.0031622776601683794, grid_extensions 0, at_edge_after_extension False
- LightGBM: W: num_leaves 4, min_child_samples 20, trees_at_limit False; C: num_leaves 8, min_child_samples 20, trees_at_limit False; Q: num_leaves 4, min_child_samples 20, trees_at_limit False; W+C: num_leaves 4, min_child_samples 20, trees_at_limit False; W+Q: num_leaves 4, min_child_samples 20, trees_at_limit False; C+Q: num_leaves 4, min_child_samples 50, trees_at_limit False; W+C+Q: num_leaves 4, min_child_samples 50, trees_at_limit False

## Not available

- newly: AutoGluon network (pooled, FedAvg, DCFed), MLP 32-16, pooled: no saved run was trained on this cohort; new training required (experiment E3)

Reused v30 runs: selection and AUROC recomputed here equal the stored values in all 28 cases: True.
