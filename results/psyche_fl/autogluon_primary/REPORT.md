# FedAvg and DCFed with native AutoGluon NN_TORCH as the local model: all seven input configurations

Outcome: PHQ-9 of 10 or more 3 months ahead. Evaluation: 1073 assessments of 487 validation participants (334 positive). This is the validation cohort of the main study, which was used for selection there and scored in earlier follow-ups: a reused cohort, and five seeds are not an independent or external validation. The test participants were not read. Learning rate and round were chosen on held-out training participants (inner participants) only.

Combination over seeds: metric per seed (DCFed and local: mean over the 5 client models), then mean over the 5 seeds; the same inside every bootstrap draw of whole validation participants. 95% CIs: 2000 draws of whole participants, same draws for all rows.

### Selected models (learning rate and round chosen on the inner participants)

| Input | FedAvg AUROC (95% CI) | DCFed AUROC (95% CI) | FedAvg minus DCFed, AUROC | FedAvg higher in seeds | FedAvg AUPRC | DCFed AUPRC | FedAvg minus DCFed, AUPRC |
|---|---|---|---|---|---|---|---|
| W | 0.682 (0.637 to 0.725) | 0.659 (0.619 to 0.697) | +0.023 (+0.015 to +0.030) | 5 of 5 | 0.472 (0.414 to 0.540) | 0.452 (0.400 to 0.512) | +0.019 (+0.010 to +0.030) |
| C | 0.762 (0.721 to 0.801) | 0.738 (0.699 to 0.776) | +0.024 (+0.014 to +0.034) | 5 of 5 | 0.596 (0.525 to 0.665) | 0.558 (0.491 to 0.626) | +0.038 (+0.022 to +0.054) |
| Q | 0.904 (0.881 to 0.924) | 0.902 (0.879 to 0.922) | +0.002 (+0.000 to +0.004) | 5 of 5 | 0.803 (0.751 to 0.849) | 0.797 (0.745 to 0.845) | +0.006 (+0.003 to +0.009) |
| W+C | 0.741 (0.697 to 0.784) | 0.723 (0.681 to 0.763) | +0.019 (+0.014 to +0.023) | 5 of 5 | 0.587 (0.518 to 0.653) | 0.557 (0.493 to 0.622) | +0.030 (+0.021 to +0.037) |
| W+Q | 0.894 (0.870 to 0.915) | 0.870 (0.845 to 0.891) | +0.024 (+0.019 to +0.030) | 5 of 5 | 0.790 (0.738 to 0.835) | 0.750 (0.700 to 0.797) | +0.039 (+0.024 to +0.054) |
| C+Q | 0.899 (0.876 to 0.919) | 0.880 (0.856 to 0.902) | +0.019 (+0.014 to +0.024) | 5 of 5 | 0.801 (0.749 to 0.845) | 0.769 (0.717 to 0.815) | +0.032 (+0.020 to +0.045) |
| W+C+Q | 0.887 (0.863 to 0.908) | 0.857 (0.832 to 0.880) | +0.030 (+0.023 to +0.038) | 5 of 5 | 0.782 (0.729 to 0.827) | 0.736 (0.681 to 0.785) | +0.046 (+0.031 to +0.062) |

### Fixed 50 rounds (selected learning rate, no choice of round)

| Input | FedAvg AUROC (95% CI) | DCFed AUROC (95% CI) | FedAvg minus DCFed, AUROC | FedAvg AUPRC | DCFed AUPRC | FedAvg minus DCFed, AUPRC |
|---|---|---|---|---|---|---|
| W | 0.620 (0.587 to 0.652) | 0.607 (0.577 to 0.637) | +0.013 (-0.006 to +0.031) | 0.426 (0.375 to 0.481) | 0.407 (0.363 to 0.461) | +0.019 (-0.004 to +0.040) |
| C | 0.736 (0.696 to 0.774) | 0.688 (0.651 to 0.722) | +0.048 (+0.030 to +0.065) | 0.567 (0.501 to 0.633) | 0.517 (0.457 to 0.576) | +0.050 (+0.026 to +0.076) |
| Q | 0.902 (0.879 to 0.922) | 0.901 (0.878 to 0.921) | +0.002 (+0.001 to +0.003) | 0.797 (0.743 to 0.846) | 0.793 (0.740 to 0.841) | +0.004 (-0.000 to +0.007) |
| W+C | 0.701 (0.662 to 0.739) | 0.688 (0.652 to 0.724) | +0.013 (-0.002 to +0.027) | 0.529 (0.465 to 0.593) | 0.512 (0.453 to 0.573) | +0.017 (-0.006 to +0.038) |
| W+Q | 0.848 (0.821 to 0.872) | 0.844 (0.819 to 0.867) | +0.004 (-0.007 to +0.015) | 0.688 (0.629 to 0.745) | 0.699 (0.649 to 0.748) | -0.011 (-0.035 to +0.013) |
| C+Q | 0.865 (0.839 to 0.889) | 0.844 (0.819 to 0.866) | +0.022 (+0.010 to +0.033) | 0.728 (0.667 to 0.785) | 0.711 (0.659 to 0.761) | +0.017 (-0.006 to +0.040) |
| W+C+Q | 0.833 (0.804 to 0.859) | 0.834 (0.809 to 0.857) | -0.001 (-0.014 to +0.011) | 0.683 (0.618 to 0.740) | 0.694 (0.638 to 0.746) | -0.011 (-0.041 to +0.016) |

### Benchmarks with the same network: pooled training, local training, DCFed clients after their initial local training

| Input | Pooled AUROC | Local AUROC | DCFed after initial local training | FedAvg minus pooled | DCFed minus local | DCFed selected minus after initial training |
|---|---|---|---|---|---|---|
| W | 0.684 (0.639 to 0.727) | 0.664 (0.624 to 0.703) | 0.662 (0.623 to 0.701) | -0.002 (-0.005 to +0.000) | -0.006 (-0.011 to -0.000) | -0.003 (-0.007 to +0.000) |
| C | 0.764 (0.723 to 0.802) | 0.738 (0.698 to 0.776) | 0.729 (0.690 to 0.767) | -0.002 (-0.005 to +0.001) | +0.001 (-0.003 to +0.004) | +0.010 (+0.005 to +0.014) |
| Q | 0.905 (0.881 to 0.924) | 0.902 (0.879 to 0.922) | 0.902 (0.880 to 0.922) | -0.000 (-0.001 to +0.001) | +0.000 (-0.000 to +0.000) | +0.000 (-0.002 to +0.002) |
| W+C | 0.744 (0.701 to 0.787) | 0.722 (0.680 to 0.765) | 0.721 (0.679 to 0.763) | -0.003 (-0.008 to +0.002) | +0.000 (-0.005 to +0.006) | +0.001 (-0.001 to +0.004) |
| W+Q | 0.890 (0.865 to 0.911) | 0.869 (0.844 to 0.891) | 0.868 (0.843 to 0.889) | +0.004 (+0.002 to +0.007) | +0.001 (-0.001 to +0.002) | +0.002 (-0.000 to +0.004) |
| C+Q | 0.900 (0.878 to 0.920) | 0.880 (0.856 to 0.902) | 0.877 (0.853 to 0.899) | -0.001 (-0.004 to +0.001) | +0.000 (-0.001 to +0.001) | +0.003 (+0.001 to +0.005) |
| W+C+Q | 0.886 (0.863 to 0.907) | 0.856 (0.830 to 0.880) | 0.855 (0.829 to 0.878) | +0.001 (-0.003 to +0.005) | +0.001 (-0.001 to +0.004) | +0.002 (+0.000 to +0.005) |

### AUROC by seed, selected models

| Input | Method | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Range |
|---|---|---|---|---|---|---|---|
| W | fedavg | 0.685 | 0.674 | 0.680 | 0.686 | 0.683 | 0.674 to 0.686 |
| W | dcfed | 0.660 | 0.654 | 0.662 | 0.659 | 0.660 | 0.654 to 0.662 |
| C | fedavg | 0.764 | 0.759 | 0.757 | 0.765 | 0.765 | 0.757 to 0.765 |
| C | dcfed | 0.751 | 0.723 | 0.738 | 0.738 | 0.742 | 0.723 to 0.751 |
| Q | fedavg | 0.905 | 0.904 | 0.904 | 0.904 | 0.905 | 0.904 to 0.905 |
| Q | dcfed | 0.902 | 0.903 | 0.901 | 0.903 | 0.903 | 0.901 to 0.903 |
| W+C | fedavg | 0.746 | 0.754 | 0.729 | 0.738 | 0.740 | 0.729 to 0.754 |
| W+C | dcfed | 0.727 | 0.733 | 0.715 | 0.716 | 0.723 | 0.715 to 0.733 |
| W+Q | fedavg | 0.895 | 0.895 | 0.893 | 0.893 | 0.894 | 0.893 to 0.895 |
| W+Q | dcfed | 0.871 | 0.868 | 0.872 | 0.863 | 0.874 | 0.863 to 0.874 |
| C+Q | fedavg | 0.899 | 0.900 | 0.897 | 0.899 | 0.900 | 0.897 to 0.900 |
| C+Q | dcfed | 0.881 | 0.880 | 0.886 | 0.876 | 0.879 | 0.876 to 0.886 |
| W+C+Q | fedavg | 0.883 | 0.889 | 0.890 | 0.887 | 0.888 | 0.883 to 0.890 |
| W+C+Q | dcfed | 0.859 | 0.855 | 0.863 | 0.850 | 0.858 | 0.850 to 0.863 |

### Selection on the inner participants

| Input | Method | Learning rate | Round (or step) by seed | Inner AUROC by learning rate |
|---|---|---|---|---|
| W | fedavg | 0.001 | 2, 2, 2, 2, 2 | 0.0001: 0.710, 0.0003: 0.710, 0.001: 0.711, 0.003: 0.708, 0.01: 0.698 |
| W | dcfed | 0.0001 | 3, 2, 2, 2, 3 | 0.0001: 0.683, 0.0003: 0.681, 0.001: 0.677, 0.003: 0.661, 0.01: 0.650 |
| W | pooled | 0.0001 | 1, 2, 1, 1, 1 | 0.0001: 0.712, 0.0003: 0.711, 0.001: 0.702, 0.003: 0.700, 0.01: 0.694 |
| W | local | 0.0001 | 2, 2, 2, 2, 2 | 0.0001: 0.682, 0.0003: 0.678, 0.001: 0.664, 0.003: 0.638, 0.01: 0.643 |
| C | fedavg | 0.0003 | 17, 9, 14, 11, 9 | 0.0001: 0.726, 0.0003: 0.726, 0.001: 0.725, 0.003: 0.724, 0.01: 0.723 |
| C | dcfed | 0.0001 | 4, 2, 3, 2, 3 | 0.0001: 0.707, 0.0003: 0.703, 0.001: 0.697, 0.003: 0.688, 0.01: 0.677 |
| C | pooled | 0.0001 | 2, 4, 7, 8, 2 | 0.0001: 0.726, 0.0003: 0.725, 0.001: 0.723, 0.003: 0.725, 0.01: 0.724 |
| C | local | 0.0001 | 2, 2, 2, 2, 1 | 0.0001: 0.707, 0.0003: 0.706, 0.001: 0.694, 0.003: 0.679, 0.01: 0.676 |
| Q | fedavg | 0.01 | 13, 9, 16, 21, 8 | 0.0001: 0.886, 0.0003: 0.886, 0.001: 0.886, 0.003: 0.886, 0.01: 0.886 |
| Q | dcfed | 0.0001 | 30, 23, 20, 11, 14 | 0.0001: 0.884, 0.0003: 0.884, 0.001: 0.883, 0.003: 0.883, 0.01: 0.883 |
| Q | pooled | 0.0001 | 9, 16, 11, 14, 16 | 0.0001: 0.886, 0.0003: 0.886, 0.001: 0.886, 0.003: 0.886, 0.01: 0.886 |
| Q | local | 0.0001 | 12, 18, 11, 8, 6 | 0.0001: 0.884, 0.0003: 0.883, 0.001: 0.883, 0.003: 0.883, 0.01: 0.883 |
| W+C | fedavg | 0.0003 | 4, 3, 3, 4, 3 | 0.0001: 0.744, 0.0003: 0.744, 0.001: 0.743, 0.003: 0.740, 0.01: 0.741 |
| W+C | dcfed | 0.0001 | 2, 2, 2, 2, 2 | 0.0001: 0.719, 0.0003: 0.713, 0.001: 0.701, 0.003: 0.683, 0.01: 0.685 |
| W+C | pooled | 0.0001 | 1, 1, 0, 1, 1 | 0.0001: 0.743, 0.0003: 0.740, 0.001: 0.734, 0.003: 0.736, 0.01: 0.729 |
| W+C | local | 0.0003 | 0, 0, 0, 0, 0 | 0.0001: 0.721, 0.0003: 0.722, 0.001: 0.688, 0.003: 0.672, 0.01: 0.673 |
| W+Q | fedavg | 0.01 | 3, 1, 3, 3, 2 | 0.0001: 0.873, 0.0003: 0.873, 0.001: 0.874, 0.003: 0.877, 0.01: 0.878 |
| W+Q | dcfed | 0.0001 | 2, 2, 2, 2, 3 | 0.0001: 0.853, 0.0003: 0.850, 0.001: 0.842, 0.003: 0.839, 0.01: 0.838 |
| W+Q | pooled | 0.001 | 0, 0, 1, 0, 0 | 0.0001: 0.873, 0.0003: 0.874, 0.001: 0.875, 0.003: 0.873, 0.01: 0.868 |
| W+Q | local | 0.0001 | 3, 3, 3, 3, 3 | 0.0001: 0.852, 0.0003: 0.850, 0.001: 0.852, 0.003: 0.840, 0.01: 0.834 |
| C+Q | fedavg | 0.01 | 1, 2, 3, 3, 1 | 0.0001: 0.874, 0.0003: 0.874, 0.001: 0.875, 0.003: 0.876, 0.01: 0.876 |
| C+Q | dcfed | 0.0001 | 3, 6, 3, 1, 3 | 0.0001: 0.859, 0.0003: 0.857, 0.001: 0.852, 0.003: 0.848, 0.01: 0.846 |
| C+Q | pooled | 0.001 | 1, 0, 0, 2, 0 | 0.0001: 0.874, 0.0003: 0.874, 0.001: 0.875, 0.003: 0.874, 0.01: 0.874 |
| C+Q | local | 0.0001 | 3, 4, 4, 3, 2 | 0.0001: 0.859, 0.0003: 0.858, 0.001: 0.857, 0.003: 0.849, 0.01: 0.843 |
| W+C+Q | fedavg | 0.01 | 4, 2, 3, 2, 2 | 0.0001: 0.867, 0.0003: 0.867, 0.001: 0.869, 0.003: 0.871, 0.01: 0.872 |
| W+C+Q | dcfed | 0.0001 | 2, 2, 2, 1, 2 | 0.0001: 0.839, 0.0003: 0.835, 0.001: 0.829, 0.003: 0.825, 0.01: 0.825 |
| W+C+Q | pooled | 0.001 | 0, 0, 1, 0, 0 | 0.0001: 0.867, 0.0003: 0.868, 0.001: 0.870, 0.003: 0.869, 0.01: 0.867 |
| W+C+Q | local | 0.0001 | 2, 2, 3, 3, 2 | 0.0001: 0.839, 0.0003: 0.835, 0.001: 0.835, 0.003: 0.817, 0.01: 0.816 |

### Change in AUROC when an input category is added (selected models)

| Input added | Comparison | FedAvg (95% CI) | DCFed (95% CI) |
|---|---|---|---|
| Wearable | W+C against C | -0.021 (-0.049 to +0.007) | -0.016 (-0.036 to +0.006) |
| Wearable | W+Q against Q | -0.011 (-0.018 to -0.003) | -0.033 (-0.042 to -0.023) |
| Wearable | W+C+Q against C+Q | -0.012 (-0.018 to -0.005) | -0.023 (-0.032 to -0.015) |
| Context | W+C against W | +0.060 (+0.034 to +0.085) | +0.064 (+0.041 to +0.087) |
| Context | C+Q against Q | -0.005 (-0.012 to +0.002) | -0.022 (-0.031 to -0.013) |
| Context | W+C+Q against W+Q | -0.007 (-0.014 to +0.000) | -0.013 (-0.023 to -0.003) |
| Questionnaire | W+Q against W | +0.212 (+0.170 to +0.255) | +0.211 (+0.175 to +0.246) |
| Questionnaire | C+Q against C | +0.137 (+0.103 to +0.171) | +0.142 (+0.110 to +0.175) |
| Questionnaire | W+C+Q against W+C | +0.146 (+0.108 to +0.184) | +0.134 (+0.104 to +0.165) |

### Payload bytes, all 5 clients, both directions (identical for every seed and learning rate)

| Input | Inputs | Weights | Method | Set-up: scaling | Set-up: reference inputs | Per round, up | Per round, down | Final broadcast | 50 rounds, MB | Selected round (mean) | To selected round, MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W | 111 | 64130 | fedavg | 22200 | 0 | 1282620 | 1282600 | 1282600 | 129.57 | 2.0 | 6.44 |
| W | 111 | 64130 | dcfed | 22200 | 1096680 | 19800 | 6175 | 0 | 2.42 | 2.4 | 1.18 |
| C | 39 | 54914 | fedavg | 7800 | 0 | 1098300 | 1098280 | 1098280 | 110.94 | 12.0 | 27.47 |
| C | 39 | 54914 | dcfed | 7800 | 385320 | 19800 | 6175 | 0 | 1.69 | 2.8 | 0.47 |
| Q | 4 | 50434 | fedavg | 800 | 0 | 1008700 | 1008680 | 1008680 | 101.88 | 13.4 | 28.04 |
| Q | 4 | 50434 | dcfed | 800 | 39520 | 19800 | 6175 | 0 | 1.34 | 19.6 | 0.55 |
| W+C | 150 | 69122 | fedavg | 30000 | 0 | 1382460 | 1382440 | 1382440 | 139.66 | 3.4 | 10.81 |
| W+C | 150 | 69122 | dcfed | 30000 | 1482000 | 19800 | 6175 | 0 | 2.81 | 2.0 | 1.56 |
| W+Q | 115 | 64642 | fedavg | 23000 | 0 | 1292860 | 1292840 | 1292840 | 130.60 | 2.4 | 7.52 |
| W+Q | 115 | 64642 | dcfed | 23000 | 1136200 | 19800 | 6175 | 0 | 2.46 | 2.2 | 1.22 |
| C+Q | 43 | 55426 | fedavg | 8600 | 0 | 1108540 | 1108520 | 1108520 | 111.97 | 2.0 | 5.55 |
| C+Q | 43 | 55426 | dcfed | 8600 | 424840 | 19800 | 6175 | 0 | 1.73 | 3.2 | 0.52 |
| W+C+Q | 154 | 69634 | fedavg | 30800 | 0 | 1392700 | 1392680 | 1392680 | 140.69 | 2.6 | 8.67 |
| W+C+Q | 154 | 69634 | dcfed | 30800 | 1521520 | 19800 | 6175 | 0 | 2.85 | 1.8 | 1.60 |

### Matched byte budgets (each method: the round chosen on the inner participants among the rounds it completes within the budget)

| Input | Budget | MB | FedAvg rounds possible | DCFed rounds possible | FedAvg AUROC | DCFed AUROC | FedAvg minus DCFed (95% CI) | Note |
|---|---|---|---|---|---|---|---|---|
| W | FedAvg 1 round | 3.87 | 1 | 50 | 0.683 | 0.659 | +0.024 (+0.015 to +0.033) |  |
| W | FedAvg 2 rounds | 6.44 | 2 | 50 | 0.682 | 0.659 | +0.023 (+0.015 to +0.030) |  |
| W | FedAvg 5 rounds | 14.13 | 5 | 50 | 0.682 | 0.659 | +0.023 (+0.015 to +0.030) |  |
| W | FedAvg 10 rounds | 26.96 | 10 | 50 | 0.682 | 0.659 | +0.023 (+0.015 to +0.030) |  |
| W | FedAvg 50 rounds | 129.57 | 50 | 50 | 0.682 | 0.659 | +0.023 (+0.015 to +0.030) |  |
| W | DCFed 50 rounds | 2.42 | 0 | 50 | 0.509 | 0.659 | -0.150 (-0.189 to -0.111) | FedAvg: initial model, no training |
| C | FedAvg 1 round | 3.30 | 1 | 50 | 0.671 | 0.738 | -0.068 (-0.095 to -0.040) |  |
| C | FedAvg 2 rounds | 5.50 | 2 | 50 | 0.740 | 0.738 | +0.002 (-0.005 to +0.010) |  |
| C | FedAvg 5 rounds | 12.09 | 5 | 50 | 0.757 | 0.738 | +0.019 (+0.013 to +0.024) |  |
| C | FedAvg 10 rounds | 23.07 | 10 | 50 | 0.762 | 0.738 | +0.024 (+0.015 to +0.033) |  |
| C | FedAvg 50 rounds | 110.94 | 50 | 50 | 0.762 | 0.738 | +0.024 (+0.014 to +0.034) |  |
| C | DCFed 50 rounds | 1.69 | 0 | 50 | 0.503 | 0.738 | -0.235 (-0.275 to -0.194) | FedAvg: initial model, no training |
| Q | FedAvg 1 round | 3.03 | 1 | 50 | 0.902 | 0.902 | -0.001 (-0.002 to +0.001) |  |
| Q | FedAvg 2 rounds | 5.04 | 2 | 50 | 0.904 | 0.902 | +0.001 (+0.000 to +0.002) |  |
| Q | FedAvg 5 rounds | 11.10 | 5 | 50 | 0.904 | 0.902 | +0.002 (+0.001 to +0.003) |  |
| Q | FedAvg 10 rounds | 21.18 | 10 | 50 | 0.905 | 0.902 | +0.002 (+0.001 to +0.004) |  |
| Q | FedAvg 50 rounds | 101.88 | 50 | 50 | 0.904 | 0.902 | +0.002 (+0.000 to +0.004) |  |
| Q | DCFed 50 rounds | 1.34 | 0 | 50 | 0.702 | 0.902 | -0.201 (-0.225 to -0.177) | FedAvg: initial model, no training |
| W+C | FedAvg 1 round | 4.18 | 1 | 50 | 0.669 | 0.723 | -0.054 (-0.077 to -0.032) |  |
| W+C | FedAvg 2 rounds | 6.94 | 2 | 50 | 0.727 | 0.723 | +0.005 (-0.004 to +0.014) |  |
| W+C | FedAvg 5 rounds | 15.24 | 5 | 50 | 0.741 | 0.723 | +0.019 (+0.014 to +0.023) |  |
| W+C | FedAvg 10 rounds | 29.06 | 10 | 50 | 0.741 | 0.723 | +0.019 (+0.014 to +0.023) |  |
| W+C | FedAvg 50 rounds | 139.66 | 50 | 50 | 0.741 | 0.723 | +0.019 (+0.014 to +0.023) |  |
| W+C | DCFed 50 rounds | 2.81 | 0 | 50 | 0.488 | 0.723 | -0.234 (-0.276 to -0.190) | FedAvg: initial model, no training |
| W+Q | FedAvg 1 round | 3.90 | 1 | 50 | 0.892 | 0.870 | +0.023 (+0.018 to +0.028) |  |
| W+Q | FedAvg 2 rounds | 6.49 | 2 | 50 | 0.895 | 0.870 | +0.025 (+0.020 to +0.030) |  |
| W+Q | FedAvg 5 rounds | 14.24 | 5 | 50 | 0.894 | 0.870 | +0.024 (+0.019 to +0.030) |  |
| W+Q | FedAvg 10 rounds | 27.17 | 10 | 50 | 0.894 | 0.870 | +0.024 (+0.019 to +0.030) |  |
| W+Q | FedAvg 50 rounds | 130.60 | 50 | 50 | 0.894 | 0.870 | +0.024 (+0.019 to +0.030) |  |
| W+Q | DCFed 50 rounds | 2.46 | 0 | 50 | 0.479 | 0.870 | -0.391 (-0.420 to -0.361) | FedAvg: initial model, no training |
| C+Q | FedAvg 1 round | 3.33 | 1 | 50 | 0.900 | 0.880 | +0.019 (+0.015 to +0.024) |  |
| C+Q | FedAvg 2 rounds | 5.55 | 2 | 50 | 0.899 | 0.880 | +0.019 (+0.014 to +0.023) |  |
| C+Q | FedAvg 5 rounds | 12.20 | 5 | 50 | 0.899 | 0.880 | +0.019 (+0.014 to +0.024) |  |
| C+Q | FedAvg 10 rounds | 23.29 | 10 | 50 | 0.899 | 0.880 | +0.019 (+0.014 to +0.024) |  |
| C+Q | FedAvg 50 rounds | 111.97 | 50 | 50 | 0.899 | 0.880 | +0.019 (+0.014 to +0.024) |  |
| C+Q | DCFed 50 rounds | 1.73 | 0 | 50 | 0.488 | 0.880 | -0.392 (-0.420 to -0.362) | FedAvg: initial model, no training |
| W+C+Q | FedAvg 1 round | 4.21 | 1 | 50 | 0.886 | 0.857 | +0.029 (+0.024 to +0.035) |  |
| W+C+Q | FedAvg 2 rounds | 6.99 | 2 | 50 | 0.888 | 0.857 | +0.031 (+0.024 to +0.039) |  |
| W+C+Q | FedAvg 5 rounds | 15.35 | 5 | 50 | 0.887 | 0.857 | +0.030 (+0.023 to +0.038) |  |
| W+C+Q | FedAvg 10 rounds | 29.28 | 10 | 50 | 0.887 | 0.857 | +0.030 (+0.023 to +0.038) |  |
| W+C+Q | FedAvg 50 rounds | 140.69 | 50 | 50 | 0.887 | 0.857 | +0.030 (+0.023 to +0.038) |  |
| W+C+Q | DCFed 50 rounds | 2.85 | 0 | 50 | 0.503 | 0.857 | -0.354 (-0.383 to -0.324) | FedAvg: initial model, no training |

### Pseudo-labels of DCFed at the selected learning rate, all 50 rounds and 5 seeds

| Input | Retained per round | Positive pseudo-labels, % | Truly positive among retained, % | Agreement with hidden labels, % | Sensitivity, % | Epochs kept from the initial training (mean) |
|---|---|---|---|---|---|---|
| W | 247 | 2.0 | 22.0 | 79.1 | 7.2 | 13.7 |
| C | 247 | 5.4 | 21.7 | 81.2 | 19.0 | 11.5 |
| Q | 247 | 13.1 | 14.7 | 97.3 | 85.5 | 12.8 |
| W+C | 247 | 2.3 | 18.2 | 83.6 | 11.0 | 11.2 |
| W+Q | 247 | 6.1 | 11.9 | 93.4 | 48.0 | 16.0 |
| C+Q | 247 | 10.1 | 13.2 | 96.1 | 73.4 | 15.2 |
| W+C+Q | 247 | 8.1 | 13.8 | 93.9 | 57.3 | 14.1 |

## Verification over all jobs

```
{
 "jobs": 175,
 "autogluon_versions": [
  "1.6.3"
 ],
 "model_classes": [
  "autogluon.tabular.models.tabular_nn.torch.tabular_nn_torch.TabularNeuralNetTorchModel"
 ],
 "network_classes": [
  "autogluon.tabular.models.tabular_nn.torch.torch_network_modules.EmbedNet"
 ],
 "inputs_all_continuous_single_column": true,
 "input_order_hashes_by_config": {
  "W": [
   "0eca6cfa9b18557a"
  ],
  "C": [
   "892bb552689b3fba"
  ],
  "Q": [
   "f6352e3cff3910ad"
  ],
  "W+C": [
   "bcaa19a453802b31"
  ],
  "W+Q": [
   "e072d73f0e56ad1a"
  ],
  "C+Q": [
   "942babc47cb6abb9"
  ],
  "W+C+Q": [
   "a71eb5b60659bae9"
  ]
 },
 "clients_identical_on_reference_inputs": true,
 "max_gap_to_independent_scaling": 0.0,
 "fedavg": {
  "loaded_equals_sent": true,
  "trained_from_loaded": true,
  "returned_differs": true,
  "bytes_as_expected": true,
  "weight_shapes_identical": true
 },
 "fedavg_max_gap_server_mean": 1.1920928955078125e-07,
 "fedavg_weight_messages_per_job": [
  505
 ],
 "fedavg_jobs_where_some_round_returned_identical_weights": 0,
 "dcfed": {
  "bytes_as_expected": true,
  "client_models_differ_every_round": true,
  "trained_on_returned_pseudo_labels": true,
  "rows_as_expected": true,
  "reference_predictions_valid": false
 },
 "dcfed_weight_messages": 0,
 "dcfed_message_types": [
  "predictions, uncertainties, performance, size",
  "reference set features",
  "retained indices and pseudo-labels",
  "scaling statistics"
 ],
 "dcfed_jobs_with_invalid_reference_predictions": 4,
 "failed_method_runs": 10,
 "seconds_mean": {
  "fedavg": 10.81979137838856,
  "dcfed": 19.85881985931427
 }
}
```

Failed method runs (non-finite or constant predictions at some step): 10.

```
[{"config": "W+C", "method": "local", "lr": 0.01, "seed": 1, "steps_failed": 1}, {"config": "W+C", "method": "dcfed", "lr": 0.01, "seed": 2, "steps_failed": 8}, {"config": "W+C", "method": "local", "lr": 0.01, "seed": 2, "steps_failed": 8}, {"config": "W+C", "method": "local", "lr": 0.01, "seed": 3, "steps_failed": 2}, {"config": "W+C", "method": "local", "lr": 0.01, "seed": 5, "steps_failed": 2}, {"config": "W+Q", "method": "local", "lr": 0.01, "seed": 2, "steps_failed": 9}, {"config": "W+Q", "method": "dcfed", "lr": 0.01, "seed": 4, "steps_failed": 1}, {"config": "W+Q", "method": "dcfed", "lr": 0.01, "seed": 5, "steps_failed": 13}, {"config": "W+C+Q", "method": "dcfed", "lr": 0.01, "seed": 2, "steps_failed": 7}, {"config": "W+C+Q", "method": "pooled", "lr": 0.01, "seed": 4, "steps_failed": 4}]
```
