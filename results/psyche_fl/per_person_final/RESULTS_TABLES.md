# Final internal evaluation on a previously evaluated partition. Earlier models of this project were scored on these participants, which can introduce optimism; this does not replace independent external validation.

Counts: {"participants_with_a_row": 489, "visits": 1097, "eligible_visits": 776, "eligible_participants": 389, "newly_elevated": 109, "eligible_visits_with_earlier_labels": 387, "participants_with_such_a_visit": 254, "newly_elevated_among_visits_with_earlier_labels": 36, "eligible_visits_using_the_shared_model_as_fallback": 389, "visits_with_earlier_labels_of_one_class_only": 387}

### Table A. MAIN COMPARISON: eligible evaluation visits with earlier labels (same visits, identical inputs)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 387 | 254 | 36 | none | 0 | 0 | 351 | 36 | 0.907 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 387 | 254 | 36 | 5 | 28.0 | 108.0 | 243.0 | 8.0 | 0.700 | 0.735 | 0.778 | 0.692 | 0.206 | 0.837 (0.768-0.899) | 0.343 |
| fedavg | W | 387 | 254 | 36 | 0.0644, 0.0776, 0.0705, 0.0902, 0.105 | 20.6 | 151.6 | 199.4 | 15.4 | 0.568 | 0.570 | 0.572 | 0.568 | 0.122 | 0.601 (0.499-0.696) | 0.164 |
| personalized | W | 387 | 254 | 36 | 0.083, 0.094, 0.0945, 0.0967, 0.0905 | 10.6 | 80.0 | 271.0 | 25.4 | 0.728 | 0.533 | 0.294 | 0.772 | 0.122 | 0.539 (0.440-0.637) | 0.168 |
| local | W | 387 | 254 | 36 | 0.0105, 0.0394, 0.0153, 0.0744, 0.0495 | 8.4 | 75.0 | 276.0 | 27.6 | 0.735 | 0.510 | 0.233 | 0.786 | 0.131 | 0.491 (0.392-0.591) | 0.126 |
| fedavg | W+H | 387 | 254 | 36 | 0.124, 0.132, 0.103, 0.0837, 0.11 | 13.6 | 101.8 | 249.2 | 22.4 | 0.679 | 0.544 | 0.378 | 0.710 | 0.118 | 0.561 (0.468-0.648) | 0.115 |
| personalized | W+H | 387 | 254 | 36 | 0.117, 0.0588, 0.0604, 0.0641, 0.0984 | 14.8 | 121.4 | 229.6 | 21.2 | 0.632 | 0.533 | 0.411 | 0.654 | 0.153 | 0.541 (0.449-0.634) | 0.168 |
| local | W+H | 387 | 254 | 36 | 0.0846, 0.142, 0.0986, 0.0986, 0.124 | 15.0 | 148.8 | 202.2 | 21.0 | 0.561 | 0.496 | 0.417 | 0.576 | 0.097 | 0.495 (0.393-0.599) | 0.131 |
| fedavg | W+Q | 387 | 254 | 36 | 0.0531, 0.0691, 0.116, 0.149, 0.113 | 22.8 | 76.2 | 274.8 | 13.2 | 0.769 | 0.708 | 0.633 | 0.783 | 0.234 | 0.816 (0.761-0.865) | 0.256 |
| personalized | W+Q | 387 | 254 | 36 | 0.0741, 0.0838, 0.0726, 0.0752, 0.0955 | 18.8 | 91.8 | 259.2 | 17.2 | 0.718 | 0.630 | 0.522 | 0.738 | 0.180 | 0.652 (0.556-0.748) | 0.208 |
| local | W+Q | 387 | 254 | 36 | 0.0517, 0.0143, 0.0137, 0.0121, 0.0111 | 11.0 | 113.6 | 237.4 | 25.0 | 0.642 | 0.491 | 0.306 | 0.676 | 0.090 | 0.501 (0.402-0.599) | 0.126 |
| fedavg | W+H+Q | 387 | 254 | 36 | 0.101, 0.0781, 0.111, 0.104, 0.0966 | 21.0 | 69.0 | 282.0 | 15.0 | 0.783 | 0.693 | 0.583 | 0.803 | 0.234 | 0.803 (0.746-0.856) | 0.244 |
| personalized | W+H+Q | 387 | 254 | 36 | 0.0943, 0.0746, 0.0781, 0.0814, 0.109 | 14.0 | 66.0 | 285.0 | 22.0 | 0.773 | 0.600 | 0.389 | 0.812 | 0.171 | 0.647 (0.557-0.733) | 0.190 |
| local | W+H+Q | 387 | 254 | 36 | 0.145, 0.11, 0.112, 0.125, 0.0731 | 12.4 | 110.6 | 240.4 | 23.6 | 0.653 | 0.515 | 0.344 | 0.685 | 0.120 | 0.499 (0.399-0.606) | 0.135 |
| Logistic regression, pooled | W | 387 | 254 | 36 | 0.126 | 20.0 | 110.0 | 241.0 | 16.0 | 0.674 | 0.621 | 0.556 | 0.687 | 0.154 | 0.620 (0.504-0.725) | 0.153 |
| LightGBM, pooled | W | 387 | 254 | 36 | 0.131 | 16.0 | 87.0 | 264.0 | 20.0 | 0.724 | 0.598 | 0.444 | 0.752 | 0.155 | 0.589 (0.476-0.697) | 0.157 |
| Logistic regression, pooled | W+H | 387 | 254 | 36 | 0.127 | 20.0 | 99.0 | 252.0 | 16.0 | 0.703 | 0.637 | 0.556 | 0.718 | 0.168 | 0.617 (0.502-0.721) | 0.153 |
| LightGBM, pooled | W+H | 387 | 254 | 36 | 0.132 | 16.0 | 86.0 | 265.0 | 20.0 | 0.726 | 0.600 | 0.444 | 0.755 | 0.157 | 0.587 (0.473-0.696) | 0.158 |
| Logistic regression, pooled | W+Q | 387 | 254 | 36 | 0.147 | 20.0 | 49.0 | 302.0 | 16.0 | 0.832 | 0.708 | 0.556 | 0.860 | 0.290 | 0.830 (0.771-0.883) | 0.282 |
| LightGBM, pooled | W+Q | 387 | 254 | 36 | 0.125 | 25.0 | 53.0 | 298.0 | 11.0 | 0.835 | 0.772 | 0.694 | 0.849 | 0.321 | 0.866 (0.808-0.915) | 0.408 |
| Logistic regression, pooled | W+H+Q | 387 | 254 | 36 | 0.13 | 21.0 | 56.0 | 295.0 | 15.0 | 0.817 | 0.712 | 0.583 | 0.840 | 0.273 | 0.828 (0.769-0.881) | 0.283 |
| LightGBM, pooled | W+H+Q | 387 | 254 | 36 | 0.11 | 27.0 | 62.0 | 289.0 | 9.0 | 0.817 | 0.787 | 0.750 | 0.823 | 0.303 | 0.870 (0.812-0.918) | 0.433 |

### Table B. Paired differences on the visits of Table A (95% CI from draws of whole participants)

| Comparison | Inputs | AUROC difference (primary) | Accuracy difference | Balanced accuracy difference |
|---|---|---|---|---|
| Personalized FL minus shared FedAvg (MAIN) | W | -0.062 (-0.166 to +0.039) | +0.159 (+0.124 to +0.194) | -0.037 (-0.105 to +0.031) |
| Local only minus shared FedAvg | W | -0.109 (-0.237 to +0.024) | +0.166 (+0.113 to +0.224) | -0.060 (-0.145 to +0.028) |
| Personalized FL minus shared FedAvg | W+H | -0.020 (-0.127 to +0.084) | -0.048 (-0.090 to -0.006) | -0.011 (-0.079 to +0.061) |
| Local only minus shared FedAvg | W+H | -0.066 (-0.210 to +0.080) | -0.118 (-0.184 to -0.054) | -0.048 (-0.148 to +0.057) |
| Personalized FL minus shared FedAvg | W+Q | -0.164 (-0.258 to -0.070) | -0.051 (-0.090 to -0.013) | -0.078 (-0.165 to +0.012) |
| Local only minus shared FedAvg | W+Q | -0.315 (-0.433 to -0.200) | -0.127 (-0.181 to -0.072) | -0.217 (-0.311 to -0.120) |
| Personalized FL minus shared FedAvg | W+H+Q | -0.156 (-0.246 to -0.070) | -0.010 (-0.046 to +0.026) | -0.093 (-0.176 to -0.007) |
| Local only minus shared FedAvg | W+H+Q | -0.304 (-0.432 to -0.181) | -0.130 (-0.181 to -0.077) | -0.179 (-0.289 to -0.066) |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 39 | 3.6 | 32.4 | 35.4 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 39 | 18.2 | 17.8 | 20.8 |
| fedavg | W | 39 | 7.0 | 29.0 | 32.0 |
| personalized | W | 39 | 6.6 | 29.4 | 32.4 |
| local | W | 39 | 5.8 | 30.2 | 33.2 |
| fedavg | W+H | 39 | 4.8 | 31.2 | 34.2 |
| personalized | W+H | 39 | 6.8 | 29.2 | 32.2 |
| local | W+H | 39 | 6.6 | 29.4 | 32.4 |
| fedavg | W+Q | 39 | 11.4 | 24.6 | 27.6 |
| personalized | W+Q | 39 | 8.0 | 28.0 | 31.0 |
| local | W+Q | 39 | 5.6 | 30.4 | 33.4 |
| fedavg | W+H+Q | 39 | 10.0 | 26.0 | 29.0 |
| personalized | W+H+Q | 39 | 6.6 | 29.4 | 32.4 |
| local | W+H+Q | 39 | 7.2 | 28.8 | 31.8 |
| Logistic regression, pooled | W | 39 | 6.0 | 30.0 | 33.0 |
| LightGBM, pooled | W | 39 | 6.0 | 30.0 | 33.0 |
| Logistic regression, pooled | W+H | 39 | 5.0 | 31.0 | 34.0 |
| LightGBM, pooled | W+H | 39 | 9.0 | 27.0 | 30.0 |
| Logistic regression, pooled | W+Q | 39 | 12.0 | 24.0 | 27.0 |
| LightGBM, pooled | W+Q | 39 | 18.0 | 18.0 | 21.0 |
| Logistic regression, pooled | W+H+Q | 39 | 13.0 | 23.0 | 26.0 |
| LightGBM, pooled | W+H+Q | 39 | 18.0 | 18.0 | 21.0 |

### Table C. All eligible evaluation visits (separate analysis; personalized FL uses the shared model where no earlier label exists; local only has no model there and is not shown)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 776 | 389 | 109 | none | 0 | 0 | 667 | 109 | 0.860 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 776 | 389 | 109 | 5 | 92.0 | 255.0 | 412.0 | 17.0 | 0.649 | 0.731 | 0.844 | 0.618 | 0.265 | 0.806 (0.766-0.846) | 0.355 |
| fedavg | W | 776 | 389 | 109 | 0.0971, 0.103, 0.0812, 0.0866, 0.148 | 54.6 | 239.4 | 427.6 | 54.4 | 0.621 | 0.571 | 0.501 | 0.641 | 0.187 | 0.615 (0.555-0.672) | 0.204 |
| personalized, shared model where no earlier label | W | 776 | 389 | 109 | 0.0936, 0.0955, 0.0926, 0.0955, 0.0802 | 56.8 | 247.8 | 419.2 | 52.2 | 0.613 | 0.575 | 0.521 | 0.628 | 0.187 | 0.604 (0.548-0.657) | 0.209 |
| fedavg | W+H | 776 | 389 | 109 | 0.0729, 0.134, 0.137, 0.0938, 0.117 | 51.8 | 222.0 | 445.0 | 57.2 | 0.640 | 0.571 | 0.475 | 0.667 | 0.191 | 0.602 (0.543-0.658) | 0.192 |
| personalized, shared model where no earlier label | W+H | 776 | 389 | 109 | 0.0921, 0.0935, 0.0773, 0.0921, 0.0973 | 51.8 | 211.2 | 455.8 | 57.2 | 0.654 | 0.579 | 0.475 | 0.683 | 0.200 | 0.607 (0.552-0.657) | 0.214 |
| fedavg | W+Q | 776 | 389 | 109 | 0.0746, 0.0691, 0.0412, 0.0552, 0.109 | 94.4 | 233.0 | 434.0 | 14.6 | 0.681 | 0.758 | 0.866 | 0.651 | 0.291 | 0.825 (0.786-0.860) | 0.371 |
| personalized, shared model where no earlier label | W+Q | 776 | 389 | 109 | 0.0982, 0.086, 0.0726, 0.0809, 0.0947 | 75.4 | 235.6 | 431.4 | 33.6 | 0.653 | 0.669 | 0.692 | 0.647 | 0.246 | 0.718 (0.666-0.764) | 0.290 |
| fedavg | W+H+Q | 776 | 389 | 109 | 0.0922, 0.111, 0.0653, 0.0663, 0.0643 | 87.6 | 208.2 | 458.8 | 21.4 | 0.704 | 0.746 | 0.804 | 0.688 | 0.298 | 0.810 (0.773-0.845) | 0.350 |
| personalized, shared model where no earlier label | W+H+Q | 776 | 389 | 109 | 0.0862, 0.0804, 0.0872, 0.0838, 0.092 | 74.0 | 217.0 | 450.0 | 35.0 | 0.675 | 0.677 | 0.679 | 0.675 | 0.256 | 0.718 (0.667-0.763) | 0.284 |
| Logistic regression, pooled | W | 776 | 389 | 109 | 0.125 | 56.0 | 222.0 | 445.0 | 53.0 | 0.646 | 0.590 | 0.514 | 0.667 | 0.201 | 0.625 (0.564-0.684) | 0.210 |
| LightGBM, pooled | W | 776 | 389 | 109 | 0.114 | 59.0 | 275.0 | 392.0 | 50.0 | 0.581 | 0.564 | 0.541 | 0.588 | 0.177 | 0.604 (0.542-0.664) | 0.223 |
| Logistic regression, pooled | W+H | 776 | 389 | 109 | 0.126 | 53.0 | 217.0 | 450.0 | 56.0 | 0.648 | 0.580 | 0.486 | 0.675 | 0.196 | 0.621 (0.558-0.680) | 0.207 |
| LightGBM, pooled | W+H | 776 | 389 | 109 | 0.114 | 59.0 | 275.0 | 392.0 | 50.0 | 0.581 | 0.564 | 0.541 | 0.588 | 0.177 | 0.599 (0.537-0.662) | 0.228 |
| Logistic regression, pooled | W+Q | 776 | 389 | 109 | 0.114 | 93.0 | 208.0 | 459.0 | 16.0 | 0.711 | 0.771 | 0.853 | 0.688 | 0.309 | 0.842 (0.807-0.874) | 0.393 |
| LightGBM, pooled | W+Q | 776 | 389 | 109 | 0.133 | 87.0 | 160.0 | 507.0 | 22.0 | 0.765 | 0.779 | 0.798 | 0.760 | 0.352 | 0.857 (0.822-0.890) | 0.453 |
| Logistic regression, pooled | W+H+Q | 776 | 389 | 109 | 0.126 | 89.0 | 184.0 | 483.0 | 20.0 | 0.737 | 0.770 | 0.817 | 0.724 | 0.326 | 0.838 (0.801-0.870) | 0.388 |
| LightGBM, pooled | W+H+Q | 776 | 389 | 109 | 0.132 | 89.0 | 165.0 | 502.0 | 20.0 | 0.762 | 0.785 | 0.817 | 0.753 | 0.350 | 0.861 (0.826-0.892) | 0.460 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 78 | 11.0 | 98.0 | 67.0 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 78 | 33.7 | 75.3 | 44.3 |
| fedavg | W | 78 | 18.4 | 90.6 | 59.6 |
| personalized, shared model where no earlier label | W | 78 | 18.4 | 90.6 | 59.6 |
| fedavg | W+H | 78 | 17.8 | 91.2 | 60.2 |
| personalized, shared model where no earlier label | W+H | 78 | 19.4 | 89.6 | 58.6 |
| fedavg | W+Q | 78 | 31.0 | 78.0 | 47.0 |
| personalized, shared model where no earlier label | W+Q | 78 | 26.6 | 82.4 | 51.4 |
| fedavg | W+H+Q | 78 | 28.0 | 81.0 | 50.0 |
| personalized, shared model where no earlier label | W+H+Q | 78 | 26.4 | 82.6 | 51.6 |
| Logistic regression, pooled | W | 78 | 16.0 | 93.0 | 62.0 |
| LightGBM, pooled | W | 78 | 21.0 | 88.0 | 57.0 |
| Logistic regression, pooled | W+H | 78 | 16.0 | 93.0 | 62.0 |
| LightGBM, pooled | W+H | 78 | 23.0 | 86.0 | 55.0 |
| Logistic regression, pooled | W+Q | 78 | 32.0 | 77.0 | 46.0 |
| LightGBM, pooled | W+Q | 78 | 39.0 | 70.0 | 39.0 |
| Logistic regression, pooled | W+H+Q | 78 | 33.0 | 76.0 | 45.0 |
| LightGBM, pooled | W+H+Q | 78 | 39.0 | 70.0 | 39.0 |

### Table D. Visits without earlier labels (shared model only)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 389 | 389 | 73 | none | 0 | 0 | 316 | 73 | 0.812 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 389 | 389 | 73 | 6 | 53.0 | 112.0 | 204.0 | 20.0 | 0.661 | 0.686 | 0.726 | 0.646 | 0.321 | 0.765 (0.710-0.815) | 0.367 |
| fedavg | W | 389 | 389 | 73 | 0.0995, 0.0891, 0.0812, 0.0866, 0.148 | 36.6 | 125.0 | 191.0 | 36.4 | 0.585 | 0.553 | 0.501 | 0.604 | 0.228 | 0.611 (0.541-0.675) | 0.263 |
| fedavg | W+H | 389 | 389 | 73 | 0.0755, 0.135, 0.137, 0.0822, 0.117 | 36.6 | 122.2 | 193.8 | 36.4 | 0.592 | 0.557 | 0.501 | 0.613 | 0.232 | 0.590 (0.522-0.656) | 0.242 |
| fedavg | W+Q | 389 | 389 | 73 | 0.0817, 0.0276, 0.0424, 0.0552, 0.109 | 69.0 | 150.2 | 165.8 | 4.0 | 0.604 | 0.735 | 0.945 | 0.525 | 0.320 | 0.811 (0.764-0.851) | 0.423 |
| fedavg | W+H+Q | 389 | 389 | 73 | 0.103, 0.164, 0.0653, 0.0391, 0.0884 | 63.4 | 128.4 | 187.6 | 9.6 | 0.645 | 0.731 | 0.868 | 0.594 | 0.336 | 0.793 (0.746-0.835) | 0.406 |
| Logistic regression, pooled | W | 389 | 389 | 73 | 0.13 | 34.0 | 97.0 | 219.0 | 39.0 | 0.650 | 0.579 | 0.466 | 0.693 | 0.260 | 0.616 (0.542-0.682) | 0.271 |
| LightGBM, pooled | W | 389 | 389 | 73 | 0.114 | 39.0 | 147.0 | 169.0 | 34.0 | 0.535 | 0.535 | 0.534 | 0.535 | 0.210 | 0.596 (0.520-0.667) | 0.278 |
| Logistic regression, pooled | W+H | 389 | 389 | 73 | 0.135 | 32.0 | 92.0 | 224.0 | 41.0 | 0.658 | 0.574 | 0.438 | 0.709 | 0.258 | 0.604 (0.530-0.672) | 0.259 |
| LightGBM, pooled | W+H | 389 | 389 | 73 | 0.115 | 39.0 | 141.0 | 175.0 | 34.0 | 0.550 | 0.544 | 0.534 | 0.554 | 0.217 | 0.589 (0.513-0.664) | 0.281 |
| Logistic regression, pooled | W+Q | 389 | 389 | 73 | 0.114 | 69.0 | 130.0 | 186.0 | 4.0 | 0.656 | 0.767 | 0.945 | 0.589 | 0.347 | 0.829 (0.785-0.868) | 0.436 |
| LightGBM, pooled | W+Q | 389 | 389 | 73 | 0.136 | 62.0 | 113.0 | 203.0 | 11.0 | 0.681 | 0.746 | 0.849 | 0.642 | 0.354 | 0.831 (0.785-0.873) | 0.479 |
| Logistic regression, pooled | W+H+Q | 389 | 389 | 73 | 0.126 | 68.0 | 124.0 | 192.0 | 5.0 | 0.668 | 0.770 | 0.932 | 0.608 | 0.354 | 0.822 (0.777-0.862) | 0.437 |
| LightGBM, pooled | W+H+Q | 389 | 389 | 73 | 0.155 | 62.0 | 98.0 | 218.0 | 11.0 | 0.720 | 0.770 | 0.849 | 0.690 | 0.388 | 0.836 (0.790-0.877) | 0.484 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 39 | 7.3 | 65.7 | 31.7 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 39 | 16.9 | 56.1 | 22.1 |
| fedavg | W | 39 | 12.0 | 61.0 | 27.0 |
| fedavg | W+H | 39 | 9.8 | 63.2 | 29.2 |
| fedavg | W+Q | 39 | 17.6 | 55.4 | 21.4 |
| fedavg | W+H+Q | 39 | 17.4 | 55.6 | 21.6 |
| Logistic regression, pooled | W | 39 | 12.0 | 61.0 | 27.0 |
| LightGBM, pooled | W | 39 | 15.0 | 58.0 | 24.0 |
| Logistic regression, pooled | W+H | 39 | 10.0 | 63.0 | 29.0 |
| LightGBM, pooled | W+H | 39 | 13.0 | 60.0 | 26.0 |
| Logistic regression, pooled | W+Q | 39 | 21.0 | 52.0 | 18.0 |
| LightGBM, pooled | W+Q | 39 | 22.0 | 51.0 | 17.0 |
| Logistic regression, pooled | W+H+Q | 39 | 20.0 | 53.0 | 19.0 |
| LightGBM, pooled | W+H+Q | 39 | 20.0 | 53.0 | 19.0 |

### Table E. Visits with personal history available (feature question)

| Method | Inputs | Visits | Participants | Positives | Cut (by seed) | TP | FP | TN | FN | Accuracy | Balanced accuracy | Sensitivity | Specificity | Precision | AUROC (95% CI) | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always negative | none | 625 | 331 | 94 | none | 0 | 0 | 531 | 94 | 0.850 | 0.500 | 0.000 | 1.000 |  |  |  |
| PHQ-9 score at T (no training) | PHQ-9 at T | 625 | 331 | 94 | 5 | 79.0 | 214.0 | 317.0 | 15.0 | 0.634 | 0.719 | 0.840 | 0.597 | 0.270 | 0.795 (0.749-0.837) | 0.358 |
| fedavg | W | 625 | 331 | 94 | 0.0971, 0.0584, 0.0771, 0.0866, 0.148 | 52.8 | 232.8 | 298.2 | 41.2 | 0.562 | 0.562 | 0.562 | 0.562 | 0.188 | 0.610 (0.545-0.670) | 0.214 |
| personalized, shared model where no earlier label | W | 625 | 331 | 94 | 0.0936, 0.0955, 0.0926, 0.0946, 0.0805 | 49.2 | 205.8 | 325.2 | 44.8 | 0.599 | 0.568 | 0.523 | 0.612 | 0.194 | 0.594 (0.534-0.650) | 0.218 |
| fedavg | W+H | 625 | 331 | 94 | 0.0919, 0.134, 0.139, 0.0843, 0.117 | 44.4 | 178.0 | 353.0 | 49.6 | 0.636 | 0.569 | 0.472 | 0.665 | 0.200 | 0.595 (0.535-0.653) | 0.204 |
| personalized, shared model where no earlier label | W+H | 625 | 331 | 94 | 0.104, 0.0935, 0.0773, 0.0946, 0.0975 | 39.8 | 146.4 | 384.6 | 54.2 | 0.679 | 0.574 | 0.423 | 0.724 | 0.214 | 0.600 (0.541-0.655) | 0.226 |
| fedavg | W+Q | 625 | 331 | 94 | 0.0687, 0.0583, 0.0412, 0.0552, 0.109 | 81.4 | 201.4 | 329.6 | 12.6 | 0.658 | 0.743 | 0.866 | 0.621 | 0.290 | 0.811 (0.767-0.851) | 0.367 |
| personalized, shared model where no earlier label | W+Q | 625 | 331 | 94 | 0.0982, 0.086, 0.0814, 0.0809, 0.103 | 63.4 | 174.4 | 356.6 | 30.6 | 0.672 | 0.673 | 0.674 | 0.672 | 0.268 | 0.710 (0.654-0.764) | 0.298 |
| fedavg | W+H+Q | 625 | 331 | 94 | 0.0517, 0.111, 0.0653, 0.0663, 0.0643 | 76.8 | 181.2 | 349.8 | 17.2 | 0.683 | 0.738 | 0.817 | 0.659 | 0.300 | 0.796 (0.750-0.836) | 0.347 |
| personalized, shared model where no earlier label | W+H+Q | 625 | 331 | 94 | 0.0901, 0.0813, 0.0872, 0.0912, 0.0887 | 62.4 | 173.6 | 357.4 | 31.6 | 0.672 | 0.668 | 0.664 | 0.673 | 0.266 | 0.704 (0.649-0.758) | 0.289 |
| Logistic regression, pooled | W | 625 | 331 | 94 | 0.128 | 48.0 | 176.0 | 355.0 | 46.0 | 0.645 | 0.590 | 0.511 | 0.669 | 0.214 | 0.619 (0.552-0.682) | 0.221 |
| LightGBM, pooled | W | 625 | 331 | 94 | 0.143 | 36.0 | 126.0 | 405.0 | 58.0 | 0.706 | 0.573 | 0.383 | 0.763 | 0.222 | 0.603 (0.532-0.669) | 0.243 |
| Logistic regression, pooled | W+H | 625 | 331 | 94 | 0.1 | 70.0 | 328.0 | 203.0 | 24.0 | 0.437 | 0.563 | 0.745 | 0.382 | 0.176 | 0.611 (0.545-0.674) | 0.217 |
| LightGBM, pooled | W+H | 625 | 331 | 94 | 0.122 | 47.0 | 184.0 | 347.0 | 47.0 | 0.630 | 0.577 | 0.500 | 0.653 | 0.203 | 0.601 (0.532-0.667) | 0.260 |
| Logistic regression, pooled | W+Q | 625 | 331 | 94 | 0.144 | 75.0 | 134.0 | 397.0 | 19.0 | 0.755 | 0.773 | 0.798 | 0.748 | 0.359 | 0.828 (0.785-0.868) | 0.388 |
| LightGBM, pooled | W+Q | 625 | 331 | 94 | 0.0922 | 82.0 | 195.0 | 336.0 | 12.0 | 0.669 | 0.753 | 0.872 | 0.633 | 0.296 | 0.846 (0.804-0.882) | 0.455 |
| Logistic regression, pooled | W+H+Q | 625 | 331 | 94 | 0.13 | 76.0 | 145.0 | 386.0 | 18.0 | 0.739 | 0.768 | 0.809 | 0.727 | 0.344 | 0.823 (0.779-0.863) | 0.382 |
| LightGBM, pooled | W+H+Q | 625 | 331 | 94 | 0.0836 | 85.0 | 217.0 | 314.0 | 9.0 | 0.638 | 0.748 | 0.904 | 0.591 | 0.281 | 0.849 (0.808-0.885) | 0.458 |

Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags

| Method | Inputs | Slots | Cases found | Cases missed | False flags |
|---|---|---|---|---|---|
| Random selection (expected) | none | 62 | 9.3 | 84.7 | 52.7 |
| PHQ-9 score at T (no training) | PHQ-9 at T | 62 | 27.1 | 66.9 | 34.9 |
| fedavg | W | 62 | 15.2 | 78.8 | 46.8 |
| personalized, shared model where no earlier label | W | 62 | 14.6 | 79.4 | 47.4 |
| fedavg | W+H | 62 | 14.4 | 79.6 | 47.6 |
| personalized, shared model where no earlier label | W+H | 62 | 16.4 | 77.6 | 45.6 |
| fedavg | W+Q | 62 | 23.8 | 70.2 | 38.2 |
| personalized, shared model where no earlier label | W+Q | 62 | 22.0 | 72.0 | 40.0 |
| fedavg | W+H+Q | 62 | 22.6 | 71.4 | 39.4 |
| personalized, shared model where no earlier label | W+H+Q | 62 | 22.0 | 72.0 | 40.0 |
| Logistic regression, pooled | W | 62 | 14.0 | 80.0 | 48.0 |
| LightGBM, pooled | W | 62 | 19.0 | 75.0 | 43.0 |
| Logistic regression, pooled | W+H | 62 | 15.0 | 79.0 | 47.0 |
| LightGBM, pooled | W+H | 62 | 20.0 | 74.0 | 42.0 |
| Logistic regression, pooled | W+Q | 62 | 27.0 | 67.0 | 35.0 |
| LightGBM, pooled | W+Q | 62 | 32.0 | 62.0 | 30.0 |
| Logistic regression, pooled | W+H+Q | 62 | 28.0 | 66.0 | 34.0 |
| LightGBM, pooled | W+H+Q | 62 | 31.0 | 63.0 | 31.0 |
