# Shared and personalized federated models for newly elevated PHQ-9 scores from wearable data: analysis code

Analysis code and aggregate results for a simulated federated learning study on the PSYCHE-D data set. The study compares
shared federated averaging (FedAvg), per-person fine-tuning, and local-only training for predicting a newly elevated PHQ-9
score 3 months ahead from wearable step and sleep summaries, with one simulated client per participant. A supplementary
comparison in 5 data sets (PSYCHE-D, BCS70, NetHealth, NHANES, and an HRV and PHQ-9 data set) asks whether wearable inputs
add information to context and questionnaire inputs, with 5 simulated groups per data set.

All clients are simulated on one computer. Nothing here was deployed, and nothing here is a diagnostic or screening tool.
A PHQ-9 score of 10 or higher is a questionnaire result, not a diagnosis.

## What is in this repository

| Path | Content |
|---|---|
| `scripts/psyche_fl/ppn_*.py`, `test_ppn.py` | Primary study: one simulated client per participant (PyTorch network; shared FedAvg, per-person fine-tuning, local-only training; benchmarks; bootstrap; calibration). |
| `scripts/psyche_fl/fig*.py`, `ppn_flow.py` | Figure code and the participant flow counts. Most figures read the saved result files only. `fig_performance.py` and `fig_forest_datasets.py` take their values from tables in the manuscript file, `fig6_v44_recolour.py` recolours a figure stored in it, and `fig_calibration_pr.py` and `ppn_flow.py` need the participant-level files; the manuscript file and the participant-level files are not in this repository. |
| `references/` | The reference list of the manuscript as BibTeX and RIS (bibliographic records only, no article files). |
| `scripts/psyche_fl/agp_*.py`, `ea_*.py`, and the modules they import | PSYCHE-D part of the supplementary comparison (AutoGluon tabular network, FedAvg with 5 simulated groups; pooled logistic regression and the current PHQ-9 score as benchmarks). |
| `scripts/bcs70_fl/`, `scripts/nethealth_fl/`, `scripts/more_datasets_fl/`, `scripts/hrv_phq9_fl/` | The same supplementary analysis in BCS70, NetHealth, NHANES, and the HRV and PHQ-9 data set. |
| `results/` | Aggregate results only: JSON result files, tables, protocols, and data audits. The per-job training logs are not kept here; the training scripts write them again under `results/<analysis>/logs` when they are rerun, and the evaluation scripts read them from there. |
| `run.py` | One command to print the saved results, or to run the primary pipeline on made-up data. |

The folder layout is the one the scripts expect: every script finds the project root 2 levels above its own folder, reads
data from `research_datasets/` and writes aggregates to `results/`.

## Results that the manuscript reports

| Analysis | Result file | Written by |
|---|---|---|
| Primary study, development evaluation (validation participants) | `results/psyche_fl/per_person_newly/results.json` | `ppn_prepare.py`, `ppn_fl.py --run`, `ppn_eval.py`, `ppn_support.py` |
| Primary study, final internal evaluation (previously evaluated test partition, scored once) | `results/psyche_fl/per_person_final/results.json` | `ppn_final.py --dry-run`, `--lock`, `--final` |
| Reduced sets of wearable inputs (exploratory, development data) | `results/psyche_fl/per_person_feature_reduction/results.json` | `ppn_fewfeat.py` |
| Post hoc analyses (development data; label structure and missing inputs in every partition, without model output) | `results/psyche_fl/per_person_review/results.json`, `counts.json` | `ppn_review.py --counts`, `--train`, `--evaluate` |
| Supplementary comparison, PSYCHE-D | `results/psyche_fl/autogluon_primary/results.json`, `results/psyche_fl/early_awareness/baselines/results.json` | `agp_prepare.py`, `agp_run.py`, `agp_eval.py`, `ea_baselines.py` |
| Supplementary comparison, BCS70 | `results/bcs70_rq12/results.json` | `bcs_rq12_prepare.py`, `bcs_rq12_run.py`, `bcs_rq12_eval.py` |
| Supplementary comparison, NetHealth | `results/nethealth_rq12/results.json`, `final_results.json` | `nh_prepare.py`, `nh_run.py`, `nh_eval.py`, `nh_final_*.py` |
| Supplementary comparison, NHANES | `results/nhanes_rq12/results.json` | `nhanes_prepare.py`, `md_run.py`, `nhanes_eval.py` |
| Supplementary comparison, HRV and PHQ-9 | `results/hrv_phq9_rq12/original_job/results.json` | `hrv_job_prepare.py`, `md_run.py`, `hrv_job_eval.py` |

The exact command of each script is in the first lines of the script. The analysis plan of each analysis is the
`PROTOCOL.md` in its result folder; for the final internal evaluation it is
`results/psyche_fl/per_person_newly/final_evaluation_lock/LOCKED_EVALUATION_PLAN.md`, with the checksums of the code, data,
and development results in `LOCK.json`.

Some result files hold more than the manuscript reports. `results/psyche_fl/autogluon_primary/` comes from a job that also
trained a second federated method (DCFed) and further input sets; these values were produced by the same code and are kept
for completeness.

## Data (not included)

No participant-level data are in this repository, and none may be added. Feature tables, predictions, and model weights
are written under `research_datasets/`, which is excluded from version control.

| Data set | Source | Expected location |
|---|---|---|
| PSYCHE-D | Zenodo, Creative Commons Attribution-NonCommercial 4.0 | `research_datasets/old/psyche_d/` (`anon_processed_df.parquet`, `feature_explanations.tsv`) |
| BCS70 | UK Data Service, studies SN 8547, SN 8611, SN 9347; registration and licence required; cannot be redistributed | `~/dataset/UKDA-*-spss/` |
| NetHealth | NetHealth project, University of Notre Dame | `~/dataset/nethealth/` |
| NHANES 2011-2014 | US National Center for Health Statistics, public use files | see `scripts/more_datasets_fl/nhanes_prepare.py` |
| HRV and PHQ-9 | Figshare | `research_datasets/old/hrv_sleep_diaries/` |

The access conditions of each data set apply to anyone who reruns the code.

## Environment

Two Python environments were used; the first lines of each script name the one it ran in.

- `requirements-autogluon.txt` (Python 3.12): training with the AutoGluon tabular network, LightGBM, figures.
- `requirements-study.txt` (Python 3.11): data preparation, evaluation, tests.

## Running

Two commands work without any participant data:

```
python run.py            # prints the saved results of the study
python run.py --demo     # runs the primary pipeline on made-up data (about 4 minutes) and prints its tables
```

The first prints the main comparison and the paired differences from the saved result files. The second trains and
evaluates every method on made-up data; its numbers show that the code runs and mean nothing else. It needs the packages
of `requirements-study.txt`. The same demo can be run on GitHub without installing anything: open the Actions tab, choose
"Demo on made-up data", and press "Run workflow"; the tables appear on the page of the run.

The tests of the primary pipeline:

```
cd scripts/psyche_fl
python -m pytest test_ppn.py
```

With the data in place, run the scripts of one analysis in the order of the table above. Three safeguards are part of the
code and are kept as they were:

- Real-data runs of the primary study check `results/psyche_fl/per_person_newly/APPROVAL.json` against the checksum of the
  protocol.
- `ppn_final.py --final` scores the test partition once and checks the plan and the lock file first. The test partition
  had been scored by earlier models of this project; it is a previously evaluated partition, not an external validation.
- Several evaluation scripts refuse to run when their result file already exists.

The files listed in `LOCK.json` are unchanged copies, so their checksums match the lock.

## Limits

Simulated clients on one computer; communication is an estimate of the model payload, not measured traffic; the cohorts
are internal partitions of each data set, and none of the results is an external validation.
