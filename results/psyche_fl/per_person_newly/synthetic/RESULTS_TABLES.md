# Results tables (synthetic data, no participant data)

### Table A. MAIN COMPARISON: eligible evaluation visits with earlier labels (same visits, identical inputs)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 188 | 121 | 12 | none | 0 | 0 | 176 | 12 | 0.936 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 188 | 121 | 12 | 5 | 11.0 | 83.0 | 93.0 | 1.0 | 0.553 | 0.723 | 0.917 | 0.528 | 0.117 | 0.751 (0.606-0.879) | 0.153 |
| fedavg | W | 188 | 121 | 12 | 0.305, 0.457 | 7.5 | 102.0 | 74.0 | 4.5 | 0.434 | 0.523 | 0.625 | 0.420 | 0.068 | 0.502 (0.356-0.632) | 0.084 |
| personalized | W | 188 | 121 | 12 | 0.000903, 0.00152 | 4.0 | 40.0 | 136.0 | 8.0 | 0.745 | 0.553 | 0.333 | 0.773 | 0.096 | 0.522 (0.361-0.715) | 0.107 |
| local | W | 188 | 121 | 12 | 0.0294, 0.053 | 3.0 | 56.0 | 120.0 | 9.0 | 0.654 | 0.466 | 0.250 | 0.682 | 0.045 | 0.535 (0.437-0.627) | 0.070 |
| fedavg | W+H | 188 | 121 | 12 | 0.0539, 0.0513 | 8.5 | 81.5 | 94.5 | 3.5 | 0.548 | 0.623 | 0.708 | 0.537 | 0.097 | 0.706 (0.532-0.872) | 0.254 |
| personalized | W+H | 188 | 121 | 12 | 0.00247, 0.00498 | 7.5 | 88.0 | 88.0 | 4.5 | 0.508 | 0.562 | 0.625 | 0.500 | 0.079 | 0.598 (0.478-0.711) | 0.088 |
| local | W+H | 188 | 121 | 12 | 0.242, 0.311 | 4.0 | 59.0 | 117.0 | 8.0 | 0.644 | 0.499 | 0.333 | 0.665 | 0.041 | 0.427 (0.307-0.535) | 0.062 |
| fedavg | W+Q | 188 | 121 | 12 | 0.0199, 0.0331 | 11.5 | 120.5 | 55.5 | 0.5 | 0.356 | 0.637 | 0.958 | 0.315 | 0.087 | 0.770 (0.646-0.873) | 0.247 |
| personalized | W+Q | 188 | 121 | 12 | 0.0012, 0.00226 | 7.0 | 61.0 | 115.0 | 5.0 | 0.649 | 0.618 | 0.583 | 0.653 | 0.103 | 0.590 (0.454-0.705) | 0.088 |
| local | W+Q | 188 | 121 | 12 | 0.00262, 0.00303 | 0.5 | 35.5 | 140.5 | 11.5 | 0.750 | 0.420 | 0.042 | 0.798 | 0.010 | 0.464 (0.361-0.565) | 0.061 |
| fedavg | W+H+Q | 188 | 121 | 12 | 0.133, 0.0718 | 8.5 | 26.0 | 150.0 | 3.5 | 0.843 | 0.780 | 0.708 | 0.852 | 0.266 | 0.825 (0.680-0.936) | 0.349 |
| personalized | W+H+Q | 188 | 121 | 12 | 0.00233, 0.00316 | 6.5 | 57.5 | 118.5 | 5.5 | 0.665 | 0.607 | 0.542 | 0.673 | 0.103 | 0.641 (0.489-0.800) | 0.103 |
| local | W+H+Q | 188 | 121 | 12 | 0.00365, 0.00719 | 1.0 | 70.0 | 106.0 | 11.0 | 0.569 | 0.343 | 0.083 | 0.602 | 0.010 | 0.373 (0.278-0.506) | 0.052 |
| Logistic regression, pooled | W | 188 | 121 | 12 | 0.0986 | 9.0 | 120.0 | 56.0 | 3.0 | 0.346 | 0.534 | 0.750 | 0.318 | 0.070 | 0.599 (0.389-0.801) | 0.193 |
| LightGBM, pooled | W | 188 | 121 | 12 | 0.0379 | 11.0 | 132.0 | 44.0 | 1.0 | 0.293 | 0.583 | 0.917 | 0.250 | 0.077 | 0.625 (0.457-0.760) | 0.097 |
| Logistic regression, pooled | W+H | 188 | 121 | 12 | 0.109 | 9.0 | 47.0 | 129.0 | 3.0 | 0.734 | 0.741 | 0.750 | 0.733 | 0.161 | 0.747 (0.546-0.934) | 0.410 |
| LightGBM, pooled | W+H | 188 | 121 | 12 | 0.0824 | 9.0 | 55.0 | 121.0 | 3.0 | 0.691 | 0.719 | 0.750 | 0.688 | 0.141 | 0.791 (0.628-0.937) | 0.417 |
| Logistic regression, pooled | W+Q | 188 | 121 | 12 | 0.103 | 8.0 | 67.0 | 109.0 | 4.0 | 0.622 | 0.643 | 0.667 | 0.619 | 0.107 | 0.758 (0.615-0.876) | 0.226 |
| LightGBM, pooled | W+Q | 188 | 121 | 12 | 0.0627 | 8.0 | 49.0 | 127.0 | 4.0 | 0.718 | 0.694 | 0.667 | 0.722 | 0.140 | 0.737 (0.604-0.871) | 0.145 |
| Logistic regression, pooled | W+H+Q | 188 | 121 | 12 | 0.118 | 10.0 | 32.0 | 144.0 | 2.0 | 0.819 | 0.826 | 0.833 | 0.818 | 0.238 | 0.866 (0.744-0.979) | 0.470 |
| LightGBM, pooled | W+H+Q | 188 | 121 | 12 | 0.108 | 10.0 | 20.0 | 156.0 | 2.0 | 0.883 | 0.860 | 0.833 | 0.886 | 0.333 | 0.887 (0.726-0.981) | 0.480 |

### Table B. Paired differences on the visits of Table A (95% CI from draws of whole participants)

| Comparison | Inputs | AUROC difference (primary) | Accuracy difference | Balanced accuracy difference |
|---|---|---|---|---|
| Personalized FL minus shared FedAvg (MAIN) | W | +0.020 (-0.250 to +0.263) | +0.311 (+0.241 to +0.383) | +0.030 (-0.147 to +0.226) |
| Local only minus shared FedAvg | W | +0.033 (-0.091 to +0.161) | +0.221 (+0.154 to +0.281) | -0.057 (-0.145 to +0.025) |
| Personalized FL minus shared FedAvg | W+H | -0.108 (-0.295 to +0.084) | -0.040 (-0.120 to +0.041) | -0.060 (-0.217 to +0.088) |
| Local only minus shared FedAvg | W+H | -0.279 (-0.441 to -0.054) | +0.096 (+0.027 to +0.177) | -0.124 (-0.234 to -0.008) |
| Personalized FL minus shared FedAvg | W+Q | -0.180 (-0.331 to -0.006) | +0.293 (+0.221 to +0.372) | -0.018 (-0.147 to +0.104) |
| Local only minus shared FedAvg | W+Q | -0.306 (-0.456 to -0.159) | +0.394 (+0.300 to +0.486) | -0.217 (-0.276 to -0.152) |
| Personalized FL minus shared FedAvg | W+H+Q | -0.183 (-0.355 to +0.015) | -0.178 (-0.238 to -0.110) | -0.173 (-0.325 to +0.005) |
| Local only minus shared FedAvg | W+H+Q | -0.451 (-0.636 to -0.265) | -0.274 (-0.333 to -0.209) | -0.438 (-0.554 to -0.347) |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 19 | 1.2 | 10.8 | 17.8 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 19 | 3.8 | 8.2 | 15.2 |
| fedavg | W | 19 | 1.5 | 10.5 | 17.5 |
| personalized | W | 19 | 2.0 | 10.0 | 17.0 |
| local | W | 19 | 0.5 | 11.5 | 18.5 |
| fedavg | W+H | 19 | 3.0 | 9.0 | 16.0 |
| personalized | W+H | 19 | 0.5 | 11.5 | 18.5 |
| local | W+H | 19 | 0.5 | 11.5 | 18.5 |
| fedavg | W+Q | 19 | 4.5 | 7.5 | 14.5 |
| personalized | W+Q | 19 | 1.0 | 11.0 | 18.0 |
| local | W+Q | 19 | 0.0 | 12.0 | 19.0 |
| fedavg | W+H+Q | 19 | 7.0 | 5.0 | 12.0 |
| personalized | W+H+Q | 19 | 0.5 | 11.5 | 18.5 |
| local | W+H+Q | 19 | 0.0 | 12.0 | 19.0 |
| Logistic regression, pooled | W | 19 | 4.0 | 8.0 | 15.0 |
| LightGBM, pooled | W | 19 | 2.0 | 10.0 | 17.0 |
| Logistic regression, pooled | W+H | 19 | 6.0 | 6.0 | 13.0 |
| LightGBM, pooled | W+H | 19 | 5.0 | 7.0 | 14.0 |
| Logistic regression, pooled | W+Q | 19 | 4.0 | 8.0 | 15.0 |
| LightGBM, pooled | W+Q | 19 | 3.0 | 9.0 | 16.0 |
| Logistic regression, pooled | W+H+Q | 19 | 9.0 | 3.0 | 10.0 |
| LightGBM, pooled | W+H+Q | 19 | 8.0 | 4.0 | 11.0 |

### Table C. All eligible evaluation visits (separate analysis; personalized FL uses the shared model where no earlier label exists; local only has no model there and is not shown)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 341 | 153 | 23 | none | 0 | 0 | 318 | 23 | 0.933 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 341 | 153 | 23 | 8 | 14.0 | 42.0 | 276.0 | 9.0 | 0.850 | 0.738 | 0.609 | 0.868 | 0.250 | 0.810 (0.694-0.891) | 0.218 |
| fedavg | W | 341 | 153 | 23 | 0.257, 0.426 | 7.0 | 91.0 | 227.0 | 16.0 | 0.686 | 0.509 | 0.304 | 0.714 | 0.068 | 0.523 (0.440-0.607) | 0.078 |
| personalized, shared model where no earlier label | W | 341 | 153 | 23 | 0.0932, 0.00152 | 9.5 | 111.0 | 207.0 | 13.5 | 0.635 | 0.532 | 0.413 | 0.651 | 0.077 | 0.520 (0.403-0.623) | 0.080 |
| fedavg | W+H | 341 | 153 | 23 | 0.0792, 0.0597 | 15.0 | 131.0 | 187.0 | 8.0 | 0.592 | 0.620 | 0.652 | 0.588 | 0.106 | 0.683 (0.574-0.800) | 0.202 |
| personalized, shared model where no earlier label | W+H | 341 | 153 | 23 | 0.0845, 0.0875 | 7.0 | 58.0 | 260.0 | 16.0 | 0.783 | 0.561 | 0.304 | 0.818 | 0.108 | 0.572 (0.445-0.668) | 0.106 |
| fedavg | W+Q | 341 | 153 | 23 | 0.0654, 0.0374 | 19.0 | 160.5 | 157.5 | 4.0 | 0.518 | 0.661 | 0.826 | 0.495 | 0.110 | 0.744 (0.649-0.833) | 0.232 |
| personalized, shared model where no earlier label | W+Q | 341 | 153 | 23 | 0.0794, 0.0669 | 9.0 | 82.0 | 236.0 | 14.0 | 0.718 | 0.567 | 0.391 | 0.742 | 0.103 | 0.571 (0.440-0.676) | 0.110 |
| fedavg | W+H+Q | 341 | 153 | 23 | 0.065, 0.0718 | 16.0 | 88.5 | 229.5 | 7.0 | 0.720 | 0.709 | 0.696 | 0.722 | 0.153 | 0.790 (0.690-0.884) | 0.299 |
| personalized, shared model where no earlier label | W+H+Q | 341 | 153 | 23 | 0.0767, 0.0721 | 7.5 | 66.0 | 252.0 | 15.5 | 0.761 | 0.559 | 0.326 | 0.792 | 0.102 | 0.595 (0.467-0.706) | 0.117 |
| Logistic regression, pooled | W | 341 | 153 | 23 | 0.0968 | 18.0 | 236.0 | 82.0 | 5.0 | 0.293 | 0.520 | 0.783 | 0.258 | 0.071 | 0.589 (0.470-0.718) | 0.109 |
| LightGBM, pooled | W | 341 | 153 | 23 | 0.0473 | 16.0 | 190.0 | 128.0 | 7.0 | 0.422 | 0.549 | 0.696 | 0.403 | 0.078 | 0.592 (0.471-0.692) | 0.086 |
| Logistic regression, pooled | W+H | 341 | 153 | 23 | 0.101 | 18.0 | 173.0 | 145.0 | 5.0 | 0.478 | 0.619 | 0.783 | 0.456 | 0.094 | 0.715 (0.600-0.838) | 0.281 |
| LightGBM, pooled | W+H | 341 | 153 | 23 | 0.116 | 15.0 | 82.0 | 236.0 | 8.0 | 0.736 | 0.697 | 0.652 | 0.742 | 0.155 | 0.740 (0.642-0.850) | 0.255 |
| Logistic regression, pooled | W+Q | 341 | 153 | 23 | 0.102 | 19.0 | 145.0 | 173.0 | 4.0 | 0.563 | 0.685 | 0.826 | 0.544 | 0.116 | 0.767 (0.667-0.842) | 0.207 |
| LightGBM, pooled | W+Q | 341 | 153 | 23 | 0.0627 | 17.0 | 93.0 | 225.0 | 6.0 | 0.710 | 0.723 | 0.739 | 0.708 | 0.155 | 0.770 (0.662-0.856) | 0.204 |
| Logistic regression, pooled | W+H+Q | 341 | 153 | 23 | 0.115 | 18.0 | 83.0 | 235.0 | 5.0 | 0.742 | 0.761 | 0.783 | 0.739 | 0.178 | 0.845 (0.755-0.924) | 0.385 |
| LightGBM, pooled | W+H+Q | 341 | 153 | 23 | 0.175 | 18.0 | 33.0 | 285.0 | 5.0 | 0.889 | 0.839 | 0.783 | 0.896 | 0.353 | 0.897 (0.805-0.962) | 0.500 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 34 | 2.3 | 20.7 | 31.7 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 34 | 9.3 | 13.7 | 24.7 |
| fedavg | W | 34 | 2.5 | 20.5 | 31.5 |
| personalized, shared model where no earlier label | W | 34 | 3.0 | 20.0 | 31.0 |
| fedavg | W+H | 34 | 5.5 | 17.5 | 28.5 |
| personalized, shared model where no earlier label | W+H | 34 | 4.5 | 18.5 | 29.5 |
| fedavg | W+Q | 34 | 8.5 | 14.5 | 25.5 |
| personalized, shared model where no earlier label | W+Q | 34 | 4.0 | 19.0 | 30.0 |
| fedavg | W+H+Q | 34 | 10.5 | 12.5 | 23.5 |
| personalized, shared model where no earlier label | W+H+Q | 34 | 5.0 | 18.0 | 29.0 |
| Logistic regression, pooled | W | 34 | 4.0 | 19.0 | 30.0 |
| LightGBM, pooled | W | 34 | 1.0 | 22.0 | 33.0 |
| Logistic regression, pooled | W+H | 34 | 8.0 | 15.0 | 26.0 |
| LightGBM, pooled | W+H | 34 | 9.0 | 14.0 | 25.0 |
| Logistic regression, pooled | W+Q | 34 | 7.0 | 16.0 | 27.0 |
| LightGBM, pooled | W+Q | 34 | 4.0 | 19.0 | 30.0 |
| Logistic regression, pooled | W+H+Q | 34 | 12.0 | 11.0 | 22.0 |
| LightGBM, pooled | W+H+Q | 34 | 14.0 | 9.0 | 20.0 |

### Table D. Visits without earlier labels (shared model only)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 153 | 153 | 11 | none | 0 | 0 | 142 | 11 | 0.928 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 153 | 153 | 11 | 8 | 9.0 | 23.0 | 119.0 | 2.0 | 0.837 | 0.828 | 0.818 | 0.838 | 0.281 | 0.876 (0.769-0.943) | 0.299 |
| fedavg | W | 153 | 153 | 11 | 0.257, 0.427 | 2.5 | 31.5 | 110.5 | 8.5 | 0.739 | 0.503 | 0.227 | 0.778 | 0.067 | 0.547 (0.399-0.683) | 0.098 |
| fedavg | W+H | 153 | 153 | 11 | 0.0842, 0.0615 | 7.0 | 62.0 | 80.0 | 4.0 | 0.569 | 0.600 | 0.636 | 0.563 | 0.105 | 0.655 (0.437-0.856) | 0.167 |
| fedavg | W+Q | 153 | 153 | 11 | 0.0741, 0.0374 | 9.0 | 73.5 | 68.5 | 2.0 | 0.507 | 0.650 | 0.818 | 0.482 | 0.112 | 0.714 (0.513-0.871) | 0.242 |
| fedavg | W+H+Q | 153 | 153 | 11 | 0.0731, 0.0569 | 8.0 | 47.5 | 94.5 | 3.0 | 0.670 | 0.696 | 0.727 | 0.665 | 0.145 | 0.739 (0.554-0.892) | 0.261 |
| Logistic regression, pooled | W | 153 | 153 | 11 | 0.101 | 7.0 | 76.0 | 66.0 | 4.0 | 0.477 | 0.551 | 0.636 | 0.465 | 0.084 | 0.579 (0.386-0.772) | 0.097 |
| LightGBM, pooled | W | 153 | 153 | 11 | 0.0491 | 6.0 | 82.0 | 60.0 | 5.0 | 0.431 | 0.484 | 0.545 | 0.423 | 0.068 | 0.564 (0.424-0.714) | 0.089 |
| Logistic regression, pooled | W+H | 153 | 153 | 11 | 0.101 | 9.0 | 76.0 | 66.0 | 2.0 | 0.490 | 0.641 | 0.818 | 0.465 | 0.106 | 0.677 (0.497-0.849) | 0.165 |
| LightGBM, pooled | W+H | 153 | 153 | 11 | 0.116 | 7.0 | 47.0 | 95.0 | 4.0 | 0.667 | 0.653 | 0.636 | 0.669 | 0.130 | 0.672 (0.496-0.868) | 0.201 |
| Logistic regression, pooled | W+Q | 153 | 153 | 11 | 0.102 | 10.0 | 71.0 | 71.0 | 1.0 | 0.529 | 0.705 | 0.909 | 0.500 | 0.123 | 0.776 (0.601-0.898) | 0.229 |
| LightGBM, pooled | W+Q | 153 | 153 | 11 | 0.0632 | 9.0 | 44.0 | 98.0 | 2.0 | 0.699 | 0.754 | 0.818 | 0.690 | 0.170 | 0.807 (0.642-0.911) | 0.292 |
| Logistic regression, pooled | W+H+Q | 153 | 153 | 11 | 0.115 | 8.0 | 50.0 | 92.0 | 3.0 | 0.654 | 0.688 | 0.727 | 0.648 | 0.138 | 0.812 (0.668-0.926) | 0.342 |
| LightGBM, pooled | W+H+Q | 153 | 153 | 11 | 0.248 | 6.0 | 10.0 | 132.0 | 5.0 | 0.902 | 0.738 | 0.545 | 0.930 | 0.375 | 0.897 (0.816-0.982) | 0.579 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 15 | 1.1 | 9.9 | 13.9 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 15 | 5.3 | 5.7 | 9.7 |
| fedavg | W | 15 | 1.0 | 10.0 | 14.0 |
| fedavg | W+H | 15 | 2.5 | 8.5 | 12.5 |
| fedavg | W+Q | 15 | 3.5 | 7.5 | 11.5 |
| fedavg | W+H+Q | 15 | 3.5 | 7.5 | 11.5 |
| Logistic regression, pooled | W | 15 | 1.0 | 10.0 | 14.0 |
| LightGBM, pooled | W | 15 | 0.0 | 11.0 | 15.0 |
| Logistic regression, pooled | W+H | 15 | 1.0 | 10.0 | 14.0 |
| LightGBM, pooled | W+H | 15 | 4.0 | 7.0 | 11.0 |
| Logistic regression, pooled | W+Q | 15 | 4.0 | 7.0 | 11.0 |
| LightGBM, pooled | W+Q | 15 | 3.0 | 8.0 | 12.0 |
| Logistic regression, pooled | W+H+Q | 15 | 5.0 | 6.0 | 10.0 |
| LightGBM, pooled | W+H+Q | 15 | 6.0 | 5.0 | 9.0 |

### Table E. Visits with personal history available (feature question)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 268 | 143 | 16 | none | 0 | 0 | 252 | 16 | 0.940 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 268 | 143 | 16 | 5 | 15.0 | 122.0 | 130.0 | 1.0 | 0.541 | 0.727 | 0.938 | 0.516 | 0.109 | 0.789 (0.663-0.895) | 0.182 |
| fedavg | W | 268 | 143 | 16 | 0.257, 0.426 | 5.0 | 73.5 | 178.5 | 11.0 | 0.685 | 0.510 | 0.312 | 0.708 | 0.066 | 0.521 (0.398-0.629) | 0.076 |
| personalized, shared model where no earlier label | W | 268 | 143 | 16 | 0.0932, 0.00152 | 4.5 | 69.5 | 182.5 | 11.5 | 0.698 | 0.503 | 0.281 | 0.724 | 0.050 | 0.476 (0.344-0.629) | 0.068 |
| fedavg | W+H | 268 | 143 | 16 | 0.0539, 0.0513 | 10.5 | 113.0 | 139.0 | 5.5 | 0.558 | 0.604 | 0.656 | 0.552 | 0.087 | 0.672 (0.515-0.844) | 0.204 |
| personalized, shared model where no earlier label | W+H | 268 | 143 | 16 | 0.0845, 0.093 | 2.0 | 27.0 | 225.0 | 14.0 | 0.847 | 0.509 | 0.125 | 0.893 | 0.070 | 0.517 (0.387-0.661) | 0.071 |
| fedavg | W+Q | 268 | 143 | 16 | 0.0654, 0.0374 | 13.0 | 124.0 | 128.0 | 3.0 | 0.526 | 0.660 | 0.812 | 0.508 | 0.099 | 0.753 (0.643-0.873) | 0.213 |
| personalized, shared model where no earlier label | W+Q | 268 | 143 | 16 | 0.0794, 0.00226 | 6.5 | 88.0 | 164.0 | 9.5 | 0.636 | 0.529 | 0.406 | 0.651 | 0.063 | 0.520 (0.385-0.651) | 0.083 |
| fedavg | W+H+Q | 268 | 143 | 16 | 0.065, 0.0718 | 11.5 | 65.5 | 186.5 | 4.5 | 0.739 | 0.729 | 0.719 | 0.740 | 0.150 | 0.800 (0.673-0.911) | 0.308 |
| personalized, shared model where no earlier label | W+H+Q | 268 | 143 | 16 | 0.00233, 0.00316 | 10.5 | 136.5 | 115.5 | 5.5 | 0.470 | 0.557 | 0.656 | 0.458 | 0.072 | 0.547 (0.387-0.682) | 0.077 |
| Logistic regression, pooled | W | 268 | 143 | 16 | 0.0968 | 12.0 | 184.0 | 68.0 | 4.0 | 0.299 | 0.510 | 0.750 | 0.270 | 0.061 | 0.595 (0.426-0.782) | 0.130 |
| LightGBM, pooled | W | 268 | 143 | 16 | 0.0379 | 15.0 | 186.0 | 66.0 | 1.0 | 0.302 | 0.600 | 0.938 | 0.262 | 0.075 | 0.625 (0.501-0.734) | 0.085 |
| Logistic regression, pooled | W+H | 268 | 143 | 16 | 0.101 | 12.0 | 126.0 | 126.0 | 4.0 | 0.515 | 0.625 | 0.750 | 0.500 | 0.087 | 0.718 (0.558-0.889) | 0.330 |
| LightGBM, pooled | W+H | 268 | 143 | 16 | 0.0734 | 11.0 | 80.0 | 172.0 | 5.0 | 0.683 | 0.685 | 0.688 | 0.683 | 0.121 | 0.729 (0.558-0.894) | 0.251 |
| Logistic regression, pooled | W+Q | 268 | 143 | 16 | 0.102 | 13.0 | 109.0 | 143.0 | 3.0 | 0.582 | 0.690 | 0.812 | 0.567 | 0.107 | 0.771 (0.655-0.878) | 0.200 |
| LightGBM, pooled | W+Q | 268 | 143 | 16 | 0.0627 | 12.0 | 73.0 | 179.0 | 4.0 | 0.713 | 0.730 | 0.750 | 0.710 | 0.141 | 0.761 (0.639-0.874) | 0.137 |
| Logistic regression, pooled | W+H+Q | 268 | 143 | 16 | 0.115 | 13.0 | 55.0 | 197.0 | 3.0 | 0.784 | 0.797 | 0.812 | 0.782 | 0.191 | 0.847 (0.735-0.951) | 0.400 |
| LightGBM, pooled | W+H+Q | 268 | 143 | 16 | 0.108 | 12.0 | 33.0 | 219.0 | 4.0 | 0.862 | 0.810 | 0.750 | 0.869 | 0.267 | 0.885 (0.777-0.972) | 0.491 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 27 | 1.6 | 14.4 | 25.4 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 27 | 6.5 | 9.6 | 20.6 |
| fedavg | W | 27 | 2.5 | 13.5 | 24.5 |
| personalized, shared model where no earlier label | W | 27 | 1.5 | 14.5 | 25.5 |
| fedavg | W+H | 27 | 4.0 | 12.0 | 23.0 |
| personalized, shared model where no earlier label | W+H | 27 | 2.0 | 14.0 | 25.0 |
| fedavg | W+Q | 27 | 6.0 | 10.0 | 21.0 |
| personalized, shared model where no earlier label | W+Q | 27 | 2.0 | 14.0 | 25.0 |
| fedavg | W+H+Q | 27 | 8.0 | 8.0 | 19.0 |
| personalized, shared model where no earlier label | W+H+Q | 27 | 2.0 | 14.0 | 25.0 |
| Logistic regression, pooled | W | 27 | 5.0 | 11.0 | 22.0 |
| LightGBM, pooled | W | 27 | 1.0 | 15.0 | 26.0 |
| Logistic regression, pooled | W+H | 27 | 6.0 | 10.0 | 21.0 |
| LightGBM, pooled | W+H | 27 | 6.0 | 10.0 | 21.0 |
| Logistic regression, pooled | W+Q | 27 | 5.0 | 11.0 | 22.0 |
| LightGBM, pooled | W+Q | 27 | 2.0 | 14.0 | 25.0 |
| Logistic regression, pooled | W+H+Q | 27 | 8.0 | 8.0 | 19.0 |
| LightGBM, pooled | W+H+Q | 27 | 11.0 | 5.0 | 16.0 |
