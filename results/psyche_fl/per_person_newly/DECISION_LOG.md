# Decision log: per-person study (started 2026-12-15)

## Settled by the brief (meeting with the supervisor)
- Outcome: newly elevated score; eligible only if PHQ-9 < 10 at T. Full eligible fitting set, one participant per client.
- Three regimes with one architecture: FedAvg, personalized, local only. DCFed left out.
- Ordinary step and sleep summaries against the same plus personal-history features, other inputs fixed.
- Benchmarks: PHQ-9 at T as a ranking, pooled logistic regression, one boosting model.
- **100 federated rounds for the main run** (confirmed by the first author on 2026-12-15 as the setting from the meeting), full eligible fitting cohort (1243 clients). Five-group experiment and 100-participant pilot are separate.
- The 10-round timing run is not requested and is not a condition for the main run.

## Working choices in the code (proposals; each can be changed before the run)
| # | Choice | Why |
|---|---|---|
| W-1 | Deviation = most recent month in T-2..T minus mean of strictly earlier months, at least 2; all 27 documented statistics; 2 flags | same definition as the tested function of 2026-12-09, extended from 3 signals; the 84 regression-derived columns have no documented window and are not used for H |
| W-2 | Missing deviation -> 0 after scaling, with flags; main contrast on all visits, repeated on history-available visits | keeps the same visits in both arms without dropping visits at month 3 |
| W-3 | Scaling constants from the reference participants | a device with 1 to 3 visits cannot estimate them |
| W-4 | PyTorch network 111 -> 128 x 4 -> 2, dropout 0.1, SGD, 2 local steps, all clients each round | layer sizes of the earlier network; plain FedAvg |
| W-5 | Personalization = fine-tuning on support visits; cold-start visits use the shared model | simplest clearly specified form |
| W-6 | Earliest round on ties; a federated model must have completed at least 1 round | fixes the 2 open rules found in the earlier audit |
| W-7 | Validation participants = development evaluation; test participants closed | history of both partitions |

## Settled on 2026-12-15 (first author, second instruction)
- Main comparison: personalized FL minus shared FedAvg on the same eligible visits with earlier labels, identical inputs.
- Local only on those same visits, with coverage. No expectation about its result is stated.
- Separate analysis: personal-history features under the same model.
- All-visit fallback results reported separately. 100 rounds kept. Test set closed. Full grid not started.

## Settled on 2026-12-15 (first author, third instruction)
- Personalized FL = a separate full copy of the shared FedAvg checkpoint per person, all weights fine-tuned on that person's earlier records with known outcomes; not output-bias-only.
- Accuracy at a cut chosen on the internal holdout only; rule balances sensitivity and specificity; full confusion counts; always-negative recomputed per cohort; top-10% as a quota.
- AUROC stays the primary metric unless the supervisor approves a change. No blanket approval file.
- Working choices added (changeable before the run): W-8 cut = maximum of sensitivity + specificity - 1 on holdout visits of the same kind, lowest cut on ties, "all negative" if nothing beats chance; W-9 seeds: per-seed cut and counts, mean over seeds, participant bootstrap; W-10 one copy per person and prediction date.

## Decisions that still block the full run (recommended settings)
| # | Decision | Recommended | Alternative |
|---|---|---|---|
| D-1 | Evaluation design | A: select on the internal holdout, development evaluation in validation, one final test evaluation after a separate approval with its history disclosed | B: nested participant-grouped cross-validation |
| D-2a | Input set of the main comparison | W (ordinary step and sleep summaries), identical in the 3 regimes | W+H |
| D-2b | Holdout visits used to choose the 3 regimes of the main comparison | holdout visits with earlier labels, same rule for all 3 | all holdout visits for the shared model |
| D-3 | Earlier labels that may adapt a model | earlier eligible visits with an observed outcome (single class per person; kept and reported) | all earlier visits (67 of 1411 fitting supports would have two classes; different target) |
| D-4 | Client participation and local work | all 1243 clients every round, 2 local steps | 10% per round |
| D-5 | Margin for "no meaningful difference" | none; the CI is reported | 0.02 |
| D-6 | Personal-history feature set | 27 deviations + 2 flags | the 3 core deviations |
| D-7 | Secondary input sets with earlier PHQ-9 | include W+Q and W+H+Q | wearable inputs only |
| D-8 | Fine-tuning grid | 1, 2, 5, 10 steps, no 0-step option | allow 0 steps |
| D-10 | Threshold rule | maximum of sensitivity + specificity - 1 on the holdout | sensitivity closest to specificity; or a fixed sensitivity of 0.80 |
| D-9 | Learning rates and seeds | 0.01, 0.03, 0.1, 0.3; seeds 1 to 5; an edge selection is reported, the grid is not extended after results are seen | wider grid fixed now |

## Log
- 2026-12-15: repository audited; `ppn_prepare.py` wrote the data file (rows identical to the audited five-group file,
  test participants removed) and `data_audit.json`. No training on participant data. 20 synthetic checks pass;
  end-to-end synthetic run completed. Real runs refused by the guard (no `APPROVAL.json`).
- 2026-12-15 (later): 100 rounds fixed as the main setting; timing run dropped from the conditions. Counted for D-3: with all earlier visits as support, 1411 fitting visits would have support and 67 two classes (holdout 358 and 19). No run started; no approval file.
- 2026-12-15 (revision 2): protocol and `ppn_eval.py` changed to the new main comparison; synthetic evaluation rerun; 20 checks pass. No real-data run; no approval file.
- 2026-12-15 (revision 3): personalization documented and tested for isolation; threshold, confusion counts, per-cohort always-negative, quota and tables added to `ppn_eval.py`; `RESULTS_TABLE_LAYOUT.md` written with blank metric cells; 35 synthetic checks pass. No real-data run; no approval file; test participants not read.
- 2026-12-15 (approval): the first author approved the protocol as it stands (plain fine-tuning as the personalized arm; recommended settings for D-1 to D-10) for scope "full", without the supervisor, who is to be informed afterwards. Decisions D-1 to D-10 are therefore first-author decisions pending the supervisor's review. Penalized fine-tuning (literature recommendation) is left as a later secondary analysis. `ppn_fl.py` grid made resumable (no change to training).
