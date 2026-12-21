# Results tables (development evaluation in the validation participants of the earlier split (used before); not a final evaluation)

### Table A. MAIN COMPARISON: eligible evaluation visits with earlier labels (same visits, identical inputs)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 368 | 243 | 29 | none | 0 | 0 | 339 | 29 | 0.921 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 368 | 243 | 29 | 5 | 22.0 | 118.0 | 221.0 | 7.0 | 0.660 | 0.705 | 0.759 | 0.652 | 0.157 | 0.773 (0.694-0.841) | 0.182 |
| fedavg | W | 368 | 243 | 29 | 0.0644, 0.0776, 0.0705, 0.0902, 0.105 | 19.0 | 136.8 | 202.2 | 10.0 | 0.601 | 0.626 | 0.655 | 0.596 | 0.125 | 0.648 (0.538-0.754) | 0.149 |
| personalized | W | 368 | 243 | 29 | 0.083, 0.094, 0.0945, 0.0967, 0.0905 | 10.8 | 72.8 | 266.2 | 18.2 | 0.753 | 0.579 | 0.372 | 0.785 | 0.138 | 0.557 (0.438-0.679) | 0.227 |
| local | W | 368 | 243 | 29 | 0.0105, 0.0394, 0.0153, 0.0744, 0.0495 | 8.0 | 77.6 | 261.4 | 21.0 | 0.732 | 0.523 | 0.276 | 0.771 | 0.122 | 0.517 (0.399-0.643) | 0.212 |
| fedavg | W+H | 368 | 243 | 29 | 0.124, 0.132, 0.103, 0.0837, 0.11 | 12.0 | 90.6 | 248.4 | 17.0 | 0.708 | 0.573 | 0.414 | 0.733 | 0.118 | 0.604 (0.511-0.702) | 0.118 |
| personalized | W+H | 368 | 243 | 29 | 0.117, 0.0588, 0.0604, 0.0641, 0.0984 | 11.8 | 121.8 | 217.2 | 17.2 | 0.622 | 0.524 | 0.407 | 0.641 | 0.139 | 0.514 (0.394-0.637) | 0.215 |
| local | W+H | 368 | 243 | 29 | 0.0846, 0.142, 0.0986, 0.0986, 0.124 | 11.2 | 152.6 | 186.4 | 17.8 | 0.537 | 0.468 | 0.386 | 0.550 | 0.073 | 0.464 (0.348-0.583) | 0.186 |
| fedavg | W+Q | 368 | 243 | 29 | 0.0531, 0.0691, 0.116, 0.149, 0.113 | 18.8 | 76.2 | 262.8 | 10.2 | 0.765 | 0.712 | 0.648 | 0.775 | 0.203 | 0.806 (0.727-0.870) | 0.257 |
| personalized | W+Q | 368 | 243 | 29 | 0.0741, 0.0838, 0.0726, 0.0752, 0.0955 | 14.6 | 92.0 | 247.0 | 14.4 | 0.711 | 0.616 | 0.503 | 0.729 | 0.141 | 0.630 (0.519-0.740) | 0.251 |
| local | W+Q | 368 | 243 | 29 | 0.0517, 0.0143, 0.0137, 0.0121, 0.0111 | 11.4 | 118.6 | 220.4 | 17.6 | 0.630 | 0.522 | 0.393 | 0.650 | 0.096 | 0.529 (0.414-0.655) | 0.199 |
| fedavg | W+H+Q | 368 | 243 | 29 | 0.101, 0.0781, 0.111, 0.104, 0.0966 | 16.2 | 70.6 | 268.4 | 12.8 | 0.773 | 0.675 | 0.559 | 0.792 | 0.187 | 0.777 (0.697-0.846) | 0.223 |
| personalized | W+H+Q | 368 | 243 | 29 | 0.0943, 0.0746, 0.0781, 0.0814, 0.109 | 11.2 | 70.2 | 268.8 | 17.8 | 0.761 | 0.590 | 0.386 | 0.793 | 0.175 | 0.599 (0.476-0.720) | 0.250 |
| local | W+H+Q | 368 | 243 | 29 | 0.145, 0.11, 0.112, 0.125, 0.0731 | 9.2 | 111.0 | 228.0 | 19.8 | 0.645 | 0.495 | 0.317 | 0.673 | 0.086 | 0.472 (0.354-0.593) | 0.180 |
| Logistic regression, pooled | W | 368 | 243 | 29 | 0.126 | 16.0 | 87.0 | 252.0 | 13.0 | 0.728 | 0.648 | 0.552 | 0.743 | 0.155 | 0.649 (0.527-0.765) | 0.156 |
| LightGBM, pooled | W | 368 | 243 | 29 | 0.131 | 14.0 | 71.0 | 268.0 | 15.0 | 0.766 | 0.637 | 0.483 | 0.791 | 0.165 | 0.647 (0.533-0.755) | 0.152 |
| Logistic regression, pooled | W+H | 368 | 243 | 29 | 0.127 | 14.0 | 90.0 | 249.0 | 15.0 | 0.715 | 0.609 | 0.483 | 0.735 | 0.135 | 0.636 (0.518-0.749) | 0.147 |
| LightGBM, pooled | W+H | 368 | 243 | 29 | 0.132 | 14.0 | 64.0 | 275.0 | 15.0 | 0.785 | 0.647 | 0.483 | 0.811 | 0.179 | 0.635 (0.516-0.747) | 0.141 |
| Logistic regression, pooled | W+Q | 368 | 243 | 29 | 0.147 | 17.0 | 55.0 | 284.0 | 12.0 | 0.818 | 0.712 | 0.586 | 0.838 | 0.236 | 0.813 (0.734-0.881) | 0.262 |
| LightGBM, pooled | W+Q | 368 | 243 | 29 | 0.125 | 16.0 | 64.0 | 275.0 | 13.0 | 0.791 | 0.681 | 0.552 | 0.811 | 0.200 | 0.803 (0.723-0.872) | 0.273 |
| Logistic regression, pooled | W+H+Q | 368 | 243 | 29 | 0.13 | 17.0 | 65.0 | 274.0 | 12.0 | 0.791 | 0.697 | 0.586 | 0.808 | 0.207 | 0.797 (0.713-0.869) | 0.259 |
| LightGBM, pooled | W+H+Q | 368 | 243 | 29 | 0.11 | 17.0 | 73.0 | 266.0 | 12.0 | 0.769 | 0.685 | 0.586 | 0.785 | 0.189 | 0.802 (0.717-0.871) | 0.312 |

### Table B. Paired differences on the visits of Table A (95% CI from draws of whole participants)

| Comparison | Inputs | AUROC difference (primary) | Accuracy difference | Balanced accuracy difference |
|---|---|---|---|---|
| Personalized FL minus shared FedAvg (MAIN) | W | -0.091 (-0.212 to +0.022) | +0.152 (+0.111 to +0.194) | -0.047 (-0.125 to +0.030) |
| Local only minus shared FedAvg | W | -0.131 (-0.271 to +0.009) | +0.131 (+0.072 to +0.188) | -0.102 (-0.193 to -0.005) |
| Personalized FL minus shared FedAvg | W+H | -0.089 (-0.234 to +0.057) | -0.085 (-0.128 to -0.042) | -0.049 (-0.147 to +0.041) |
| Local only minus shared FedAvg | W+H | -0.140 (-0.304 to +0.018) | -0.171 (-0.236 to -0.105) | -0.105 (-0.228 to +0.015) |
| Personalized FL minus shared FedAvg | W+Q | -0.176 (-0.282 to -0.077) | -0.054 (-0.098 to -0.010) | -0.096 (-0.185 to -0.012) |
| Local only minus shared FedAvg | W+Q | -0.277 (-0.405 to -0.144) | -0.135 (-0.196 to -0.077) | -0.190 (-0.293 to -0.086) |
| Personalized FL minus shared FedAvg | W+H+Q | -0.178 (-0.298 to -0.063) | -0.012 (-0.048 to +0.025) | -0.086 (-0.175 to +0.002) |
| Local only minus shared FedAvg | W+H+Q | -0.304 (-0.434 to -0.171) | -0.129 (-0.184 to -0.076) | -0.180 (-0.278 to -0.080) |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 37 | 2.9 | 26.1 | 34.1 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 37 | 6.7 | 22.3 | 30.3 |
| fedavg | W | 37 | 7.4 | 21.6 | 29.6 |
| personalized | W | 37 | 6.4 | 22.6 | 30.6 |
| local | W | 37 | 5.4 | 23.6 | 31.6 |
| fedavg | W+H | 37 | 5.4 | 23.6 | 31.6 |
| personalized | W+H | 37 | 6.2 | 22.8 | 30.8 |
| local | W+H | 37 | 4.8 | 24.2 | 32.2 |
| fedavg | W+Q | 37 | 10.4 | 18.6 | 26.6 |
| personalized | W+Q | 37 | 8.4 | 20.6 | 28.6 |
| local | W+Q | 37 | 5.0 | 24.0 | 32.0 |
| fedavg | W+H+Q | 37 | 8.6 | 20.4 | 28.4 |
| personalized | W+H+Q | 37 | 9.0 | 20.0 | 28.0 |
| local | W+H+Q | 37 | 5.0 | 24.0 | 32.0 |
| Logistic regression, pooled | W | 37 | 7.0 | 22.0 | 30.0 |
| LightGBM, pooled | W | 37 | 6.0 | 23.0 | 31.0 |
| Logistic regression, pooled | W+H | 37 | 7.0 | 22.0 | 30.0 |
| LightGBM, pooled | W+H | 37 | 5.0 | 24.0 | 32.0 |
| Logistic regression, pooled | W+Q | 37 | 11.0 | 18.0 | 26.0 |
| LightGBM, pooled | W+Q | 37 | 11.0 | 18.0 | 26.0 |
| Logistic regression, pooled | W+H+Q | 37 | 10.0 | 19.0 | 27.0 |
| LightGBM, pooled | W+H+Q | 37 | 10.0 | 19.0 | 27.0 |

### Table C. All eligible evaluation visits (separate analysis; personalized FL uses the shared model where no earlier label exists; local only has no model there and is not shown)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 729 | 361 | 94 | none | 0 | 0 | 635 | 94 | 0.871 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 729 | 361 | 94 | 5 | 79.0 | 246.0 | 389.0 | 15.0 | 0.642 | 0.727 | 0.840 | 0.613 | 0.243 | 0.795 (0.749-0.838) | 0.302 |
| fedavg | W | 729 | 361 | 94 | 0.0971, 0.103, 0.0812, 0.0866, 0.148 | 51.4 | 209.6 | 425.4 | 42.6 | 0.654 | 0.608 | 0.547 | 0.670 | 0.199 | 0.631 (0.567-0.688) | 0.190 |
| personalized, shared model where no earlier label | W | 729 | 361 | 94 | 0.0936, 0.0955, 0.0926, 0.0955, 0.0802 | 54.2 | 218.0 | 417.0 | 39.8 | 0.646 | 0.617 | 0.577 | 0.657 | 0.200 | 0.624 (0.559-0.686) | 0.243 |
| fedavg | W+H | 729 | 361 | 94 | 0.0729, 0.134, 0.137, 0.0938, 0.117 | 45.6 | 196.4 | 438.6 | 48.4 | 0.664 | 0.588 | 0.485 | 0.691 | 0.191 | 0.616 (0.556-0.669) | 0.177 |
| personalized, shared model where no earlier label | W+H | 729 | 361 | 94 | 0.0921, 0.0935, 0.0773, 0.0921, 0.0973 | 46.0 | 189.4 | 445.6 | 48.0 | 0.674 | 0.596 | 0.489 | 0.702 | 0.199 | 0.618 (0.556-0.680) | 0.232 |
| fedavg | W+Q | 729 | 361 | 94 | 0.0746, 0.0691, 0.0412, 0.0552, 0.109 | 77.6 | 206.8 | 428.2 | 16.4 | 0.694 | 0.750 | 0.826 | 0.674 | 0.275 | 0.828 (0.786-0.865) | 0.374 |
| personalized, shared model where no earlier label | W+Q | 729 | 361 | 94 | 0.0982, 0.086, 0.0726, 0.0809, 0.0947 | 65.0 | 212.6 | 422.4 | 29.0 | 0.669 | 0.678 | 0.691 | 0.665 | 0.239 | 0.725 (0.667-0.779) | 0.314 |
| fedavg | W+H+Q | 729 | 361 | 94 | 0.0922, 0.111, 0.0653, 0.0663, 0.0643 | 72.0 | 187.2 | 447.8 | 22.0 | 0.713 | 0.736 | 0.766 | 0.705 | 0.280 | 0.815 (0.770-0.854) | 0.360 |
| personalized, shared model where no earlier label | W+H+Q | 729 | 361 | 94 | 0.0862, 0.0804, 0.0872, 0.0838, 0.092 | 60.8 | 191.8 | 443.2 | 33.2 | 0.691 | 0.672 | 0.647 | 0.698 | 0.243 | 0.715 (0.656-0.773) | 0.308 |
| Logistic regression, pooled | W | 729 | 361 | 94 | 0.125 | 51.0 | 202.0 | 433.0 | 43.0 | 0.664 | 0.612 | 0.543 | 0.682 | 0.202 | 0.634 (0.568-0.695) | 0.192 |
| LightGBM, pooled | W | 729 | 361 | 94 | 0.114 | 46.0 | 230.0 | 405.0 | 48.0 | 0.619 | 0.564 | 0.489 | 0.638 | 0.167 | 0.627 (0.566-0.687) | 0.194 |
| Logistic regression, pooled | W+H | 729 | 361 | 94 | 0.126 | 47.0 | 203.0 | 432.0 | 47.0 | 0.657 | 0.590 | 0.500 | 0.680 | 0.188 | 0.629 (0.563-0.689) | 0.183 |
| LightGBM, pooled | W+H | 729 | 361 | 94 | 0.114 | 49.0 | 221.0 | 414.0 | 45.0 | 0.635 | 0.587 | 0.521 | 0.652 | 0.181 | 0.638 (0.578-0.697) | 0.195 |
| Logistic regression, pooled | W+Q | 729 | 361 | 94 | 0.114 | 75.0 | 186.0 | 449.0 | 19.0 | 0.719 | 0.752 | 0.798 | 0.707 | 0.287 | 0.839 (0.796-0.877) | 0.405 |
| LightGBM, pooled | W+Q | 729 | 361 | 94 | 0.133 | 71.0 | 146.0 | 489.0 | 23.0 | 0.768 | 0.763 | 0.755 | 0.770 | 0.327 | 0.843 (0.799-0.882) | 0.441 |
| Logistic regression, pooled | W+H+Q | 729 | 361 | 94 | 0.126 | 73.0 | 164.0 | 471.0 | 21.0 | 0.746 | 0.759 | 0.777 | 0.742 | 0.308 | 0.832 (0.786-0.871) | 0.399 |
| LightGBM, pooled | W+H+Q | 729 | 361 | 94 | 0.132 | 71.0 | 153.0 | 482.0 | 23.0 | 0.759 | 0.757 | 0.755 | 0.759 | 0.317 | 0.846 (0.802-0.885) | 0.437 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 73 | 9.4 | 84.6 | 63.6 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 73 | 26.4 | 67.6 | 46.6 |
| fedavg | W | 73 | 17.2 | 76.8 | 55.8 |
| personalized, shared model where no earlier label | W | 73 | 20.2 | 73.8 | 52.8 |
| fedavg | W+H | 73 | 14.2 | 79.8 | 58.8 |
| personalized, shared model where no earlier label | W+H | 73 | 19.6 | 74.4 | 53.4 |
| fedavg | W+Q | 73 | 29.0 | 65.0 | 44.0 |
| personalized, shared model where no earlier label | W+Q | 73 | 25.8 | 68.2 | 47.2 |
| fedavg | W+H+Q | 73 | 28.6 | 65.4 | 44.4 |
| personalized, shared model where no earlier label | W+H+Q | 73 | 26.8 | 67.2 | 46.2 |
| Logistic regression, pooled | W | 73 | 16.0 | 78.0 | 57.0 |
| LightGBM, pooled | W | 73 | 16.0 | 78.0 | 57.0 |
| Logistic regression, pooled | W+H | 73 | 15.0 | 79.0 | 58.0 |
| LightGBM, pooled | W+H | 73 | 16.0 | 78.0 | 57.0 |
| Logistic regression, pooled | W+Q | 73 | 31.0 | 63.0 | 42.0 |
| LightGBM, pooled | W+Q | 73 | 33.0 | 61.0 | 40.0 |
| Logistic regression, pooled | W+H+Q | 73 | 31.0 | 63.0 | 42.0 |
| LightGBM, pooled | W+H+Q | 73 | 34.0 | 60.0 | 39.0 |

### Table D. Visits without earlier labels (shared model only)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 361 | 361 | 65 | none | 0 | 0 | 296 | 65 | 0.820 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 361 | 361 | 65 | 6 | 50.0 | 94.0 | 202.0 | 15.0 | 0.698 | 0.726 | 0.769 | 0.682 | 0.347 | 0.792 (0.740-0.845) | 0.384 |
| fedavg | W | 361 | 361 | 65 | 0.0995, 0.0891, 0.0812, 0.0866, 0.148 | 35.6 | 112.8 | 183.2 | 29.4 | 0.606 | 0.583 | 0.548 | 0.619 | 0.241 | 0.604 (0.530-0.671) | 0.233 |
| fedavg | W+H | 361 | 361 | 65 | 0.0755, 0.135, 0.137, 0.0822, 0.117 | 32.6 | 110.2 | 185.8 | 32.4 | 0.605 | 0.565 | 0.502 | 0.628 | 0.229 | 0.590 (0.518-0.655) | 0.221 |
| fedavg | W+Q | 361 | 361 | 65 | 0.0817, 0.0276, 0.0424, 0.0552, 0.109 | 57.8 | 122.4 | 173.6 | 7.2 | 0.641 | 0.738 | 0.889 | 0.586 | 0.325 | 0.817 (0.767-0.860) | 0.425 |
| fedavg | W+H+Q | 361 | 361 | 65 | 0.103, 0.164, 0.0653, 0.0391, 0.0884 | 53.4 | 105.8 | 190.2 | 11.6 | 0.675 | 0.732 | 0.822 | 0.643 | 0.342 | 0.813 (0.763-0.858) | 0.427 |
| Logistic regression, pooled | W | 361 | 361 | 65 | 0.13 | 31.0 | 91.0 | 205.0 | 34.0 | 0.654 | 0.585 | 0.477 | 0.693 | 0.254 | 0.612 (0.534-0.683) | 0.234 |
| LightGBM, pooled | W | 361 | 361 | 65 | 0.114 | 30.0 | 120.0 | 176.0 | 35.0 | 0.571 | 0.528 | 0.462 | 0.595 | 0.200 | 0.598 (0.520-0.667) | 0.243 |
| Logistic regression, pooled | W+H | 361 | 361 | 65 | 0.135 | 28.0 | 85.0 | 211.0 | 37.0 | 0.662 | 0.572 | 0.431 | 0.713 | 0.248 | 0.605 (0.527-0.676) | 0.225 |
| LightGBM, pooled | W+H | 361 | 361 | 65 | 0.115 | 34.0 | 120.0 | 176.0 | 31.0 | 0.582 | 0.559 | 0.523 | 0.595 | 0.221 | 0.615 (0.539-0.684) | 0.252 |
| Logistic regression, pooled | W+Q | 361 | 361 | 65 | 0.114 | 56.0 | 110.0 | 186.0 | 9.0 | 0.670 | 0.745 | 0.862 | 0.628 | 0.337 | 0.830 (0.781-0.875) | 0.477 |
| LightGBM, pooled | W+Q | 361 | 361 | 65 | 0.136 | 55.0 | 85.0 | 211.0 | 10.0 | 0.737 | 0.779 | 0.846 | 0.713 | 0.393 | 0.844 (0.799-0.891) | 0.508 |
| Logistic regression, pooled | W+H+Q | 361 | 361 | 65 | 0.126 | 56.0 | 98.0 | 198.0 | 9.0 | 0.704 | 0.765 | 0.862 | 0.669 | 0.364 | 0.824 (0.775-0.870) | 0.467 |
| LightGBM, pooled | W+H+Q | 361 | 361 | 65 | 0.155 | 54.0 | 71.0 | 225.0 | 11.0 | 0.773 | 0.795 | 0.831 | 0.760 | 0.432 | 0.848 (0.804-0.892) | 0.492 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 36 | 6.5 | 58.5 | 29.5 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 36 | 15.5 | 49.5 | 20.5 |
| fedavg | W | 36 | 8.4 | 56.6 | 27.6 |
| fedavg | W+H | 36 | 7.8 | 57.2 | 28.2 |
| fedavg | W+Q | 36 | 15.8 | 49.2 | 20.2 |
| fedavg | W+H+Q | 36 | 16.2 | 48.8 | 19.8 |
| Logistic regression, pooled | W | 36 | 9.0 | 56.0 | 27.0 |
| LightGBM, pooled | W | 36 | 10.0 | 55.0 | 26.0 |
| Logistic regression, pooled | W+H | 36 | 8.0 | 57.0 | 28.0 |
| LightGBM, pooled | W+H | 36 | 12.0 | 53.0 | 24.0 |
| Logistic regression, pooled | W+Q | 36 | 17.0 | 48.0 | 19.0 |
| LightGBM, pooled | W+Q | 36 | 20.0 | 45.0 | 16.0 |
| Logistic regression, pooled | W+H+Q | 36 | 16.0 | 49.0 | 20.0 |
| LightGBM, pooled | W+H+Q | 36 | 18.0 | 47.0 | 18.0 |

### Table E. Visits with personal history available (feature question)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 597 | 310 | 81 | none | 0 | 0 | 516 | 81 | 0.864 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 597 | 310 | 81 | 5 | 68.0 | 197.0 | 319.0 | 13.0 | 0.648 | 0.729 | 0.840 | 0.618 | 0.257 | 0.796 (0.748-0.845) | 0.313 |
| fedavg | W | 597 | 310 | 81 | 0.0971, 0.0584, 0.0771, 0.0866, 0.148 | 51.2 | 202.2 | 313.8 | 29.8 | 0.611 | 0.620 | 0.632 | 0.608 | 0.208 | 0.661 (0.597-0.725) | 0.216 |
| personalized, shared model where no earlier label | W | 597 | 310 | 81 | 0.0936, 0.0955, 0.0926, 0.0946, 0.0805 | 49.6 | 177.0 | 339.0 | 31.4 | 0.651 | 0.635 | 0.612 | 0.657 | 0.219 | 0.650 (0.581-0.716) | 0.276 |
| fedavg | W+H | 597 | 310 | 81 | 0.0919, 0.134, 0.139, 0.0843, 0.117 | 41.2 | 151.0 | 365.0 | 39.8 | 0.680 | 0.608 | 0.509 | 0.707 | 0.217 | 0.641 (0.579-0.701) | 0.201 |
| personalized, shared model where no earlier label | W+H | 597 | 310 | 81 | 0.104, 0.0935, 0.0773, 0.0946, 0.0975 | 39.6 | 125.4 | 390.6 | 41.4 | 0.721 | 0.623 | 0.489 | 0.757 | 0.240 | 0.638 (0.570-0.701) | 0.263 |
| fedavg | W+Q | 597 | 310 | 81 | 0.0687, 0.0583, 0.0412, 0.0552, 0.109 | 69.4 | 173.8 | 342.2 | 11.6 | 0.689 | 0.760 | 0.857 | 0.663 | 0.288 | 0.844 (0.802-0.883) | 0.394 |
| personalized, shared model where no earlier label | W+Q | 597 | 310 | 81 | 0.0982, 0.086, 0.0814, 0.0809, 0.103 | 55.4 | 149.2 | 366.8 | 25.6 | 0.707 | 0.697 | 0.684 | 0.711 | 0.274 | 0.740 (0.679-0.798) | 0.349 |
| fedavg | W+H+Q | 597 | 310 | 81 | 0.0517, 0.111, 0.0653, 0.0663, 0.0643 | 65.4 | 157.0 | 359.0 | 15.6 | 0.711 | 0.752 | 0.807 | 0.696 | 0.297 | 0.831 (0.788-0.874) | 0.384 |
| personalized, shared model where no earlier label | W+H+Q | 597 | 310 | 81 | 0.0901, 0.0813, 0.0872, 0.0912, 0.0887 | 53.0 | 141.6 | 374.4 | 28.0 | 0.716 | 0.690 | 0.654 | 0.726 | 0.277 | 0.730 (0.665-0.789) | 0.343 |
| Logistic regression, pooled | W | 597 | 310 | 81 | 0.128 | 46.0 | 145.0 | 371.0 | 35.0 | 0.698 | 0.643 | 0.568 | 0.719 | 0.241 | 0.660 (0.590-0.726) | 0.212 |
| LightGBM, pooled | W | 597 | 310 | 81 | 0.143 | 33.0 | 91.0 | 425.0 | 48.0 | 0.767 | 0.616 | 0.407 | 0.824 | 0.266 | 0.643 (0.574-0.708) | 0.207 |
| Logistic regression, pooled | W+H | 597 | 310 | 81 | 0.1 | 62.0 | 304.0 | 212.0 | 19.0 | 0.459 | 0.588 | 0.765 | 0.411 | 0.169 | 0.654 (0.585-0.720) | 0.206 |
| LightGBM, pooled | W+H | 597 | 310 | 81 | 0.122 | 43.0 | 144.0 | 372.0 | 38.0 | 0.695 | 0.626 | 0.531 | 0.721 | 0.230 | 0.659 (0.596-0.725) | 0.217 |
| Logistic regression, pooled | W+Q | 597 | 310 | 81 | 0.144 | 62.0 | 117.0 | 399.0 | 19.0 | 0.772 | 0.769 | 0.765 | 0.773 | 0.346 | 0.852 (0.811-0.892) | 0.423 |
| LightGBM, pooled | W+Q | 597 | 310 | 81 | 0.0922 | 64.0 | 174.0 | 342.0 | 17.0 | 0.680 | 0.726 | 0.790 | 0.663 | 0.269 | 0.848 (0.806-0.889) | 0.453 |
| Logistic regression, pooled | W+H+Q | 597 | 310 | 81 | 0.13 | 62.0 | 125.0 | 391.0 | 19.0 | 0.759 | 0.762 | 0.765 | 0.758 | 0.332 | 0.843 (0.802-0.886) | 0.417 |
| LightGBM, pooled | W+H+Q | 597 | 310 | 81 | 0.0836 | 71.0 | 189.0 | 327.0 | 10.0 | 0.667 | 0.755 | 0.877 | 0.634 | 0.273 | 0.852 (0.810-0.892) | 0.456 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 60 | 8.1 | 72.9 | 51.9 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 60 | 22.4 | 58.6 | 37.6 |
| fedavg | W | 60 | 16.2 | 64.8 | 43.8 |
| personalized, shared model where no earlier label | W | 60 | 19.4 | 61.6 | 40.6 |
| fedavg | W+H | 60 | 13.4 | 67.6 | 46.6 |
| personalized, shared model where no earlier label | W+H | 60 | 18.2 | 62.8 | 41.8 |
| fedavg | W+Q | 60 | 24.6 | 56.4 | 35.4 |
| personalized, shared model where no earlier label | W+Q | 60 | 23.6 | 57.4 | 36.4 |
| fedavg | W+H+Q | 60 | 25.4 | 55.6 | 34.6 |
| personalized, shared model where no earlier label | W+H+Q | 60 | 24.4 | 56.6 | 35.6 |
| Logistic regression, pooled | W | 60 | 15.0 | 66.0 | 45.0 |
| LightGBM, pooled | W | 60 | 14.0 | 67.0 | 46.0 |
| Logistic regression, pooled | W+H | 60 | 14.0 | 67.0 | 46.0 |
| LightGBM, pooled | W+H | 60 | 14.0 | 67.0 | 46.0 |
| Logistic regression, pooled | W+Q | 60 | 25.0 | 56.0 | 35.0 |
| LightGBM, pooled | W+Q | 60 | 29.0 | 52.0 | 31.0 |
| Logistic regression, pooled | W+H+Q | 60 | 27.0 | 54.0 | 33.0 |
| LightGBM, pooled | W+H+Q | 60 | 28.0 | 53.0 | 32.0 |
