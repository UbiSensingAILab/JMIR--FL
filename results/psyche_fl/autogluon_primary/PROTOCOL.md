# Full comparison of FedAvg and DCFed with native AutoGluon NN_TORCH as the local model: protocol

Written on 2026-12-10, before any model of this run was trained. Nothing below is changed after results are seen;
deviations, if any, are listed at the end with their reason and time.

## What is already known when this is written

- The main study (multilayer perceptron, 32 and 16 units) reported all seven input configurations for the test
  participants; those results and the test participants are not used here.
- A pilot with native NN_TORCH clients and wearable inputs was scored on the validation participants for seeds
  1 to 5 at five fixed rounds (`results/psyche_fl/followups/autogluon_federated/`). The present protocol differs
  from that pilot (see "Differences from the pilot"), so the wearable configuration is run again under this protocol.
- The validation participants were used for selection in the main study and were scored in earlier follow-ups and
  in the pilot. They are a reused cohort; every result of this run is labelled accordingly.

## Outcome, inputs, participants

- Outcome: PHQ-9 total score of 10 or more at the next quarterly assessment (3 months after the prediction time T).
- Inputs: wearable W (111 monthly step and sleep summaries, mean of study months T-2..T, read through the
  SensorThings layer), context C (39 items), questionnaire Q (4 earlier PHQ-9 items). Seven configurations:
  W, C, Q, W+C, W+Q, C+Q, W+C+Q. Feature construction is that of `features.py`, unchanged.
- Participant-level partition of the main study (seed 20261202), unchanged: training, reference, validation, test.
  The test participants are removed in `agp_prepare.py` before any file of this run is written and are never scored.
- Inside the training participants, 20% (stratified, seed 20261232; the same people as in the follow-ups of
  2026-12-09) are held out of fitting: the "inner" participants. The other 80% are the fitting participants.
- Clients: the main study's random assignment of the training participants to 5 simulated clients for each seed.
  A client fits on its fitting participants; its inner participants are its own held-out data.
- The labelled fitting pool is identical for FedAvg and DCFed. The reference set (228 participants, 494 assessments)
  has its labels hidden and is used by DCFed only; FedAvg does not use these participants.

## Where every training-time signal comes from (data separation)

| Signal | Data used |
|---|---|
| Scaling statistics (count, sum, sum of squares per input) | inputs of the fitting participants only; no label, no other partition |
| Model weights (both methods) | fitting participants of the client; DCFed in addition the returned reference examples with pseudo-labels |
| DCFed stopping of the initial local training (best epoch) | the client's own inner participants |
| DCFed performance value sent to the server (intersection over union, Eq. 4.1) | the client's own inner participants |
| Choice of learning rate and round (both methods and benchmarks) | all inner participants pooled |
| Reported results | validation participants (reused cohort); never used for any of the rows above |
| Hidden reference labels | read after training only, to describe the pseudo-labels |

In the main study the client-level DCFed signals came from the validation participants divided among the clients;
here they come from held-out training participants, so validation plays no part in training or selection.
`agp_prepare.py` writes the overlap counts between fitting, inner, reference and validation participants and the
number of test participants in the data file (required: all 0) before training starts.

## Local model (identical for both methods, all clients, all seeds, within a configuration)

- AutoGluon 1.6.3 (asserted). Class `TabularNeuralNetTorchModel` (key NN_TORCH) with its own `EmbedNet`: default
  hyperparameters (4 layers, 128 hidden units, ReLU, dropout 0.1, no batch normalization, Adam, weight decay
  0.000001, cross-entropy on 2 outputs), batch size 32. Only the number of inputs differs between configurations.
- The learning rate is the one tuned setting (grid below). Initial weights: built from the seed, identical for the
  FedAvg server and every DCFed client.
- Rounds are driven as in the pilot: the model's own `_train_net`, `_generate_dataset`, `_init_optimizer`;
  weights through the `state_dict`; prediction through `predict_proba`. No hand-written network.

## Handling of binary and other low-cardinality inputs (fixed before this run)

Problem found in the pilot audit: AutoGluon decides the type of each input from the data it is fitted on. An input
with exactly two distinct values (a missing value counts as one) is one-hot encoded, and an input that is entirely
missing is dropped. Fitted on a client's own data, the same input could therefore be encoded differently in
different clients, and the networks would not be compatible.

Rule of this run:
- Every input of every configuration is one numeric column in the fixed order of `feature_schema.json`. Binary
  items keep their 0/1 coding in one column; no input is one-hot encoded, embedded or dropped by any client.
- The model object of every client (and of the scoring copy) is constructed by AutoGluon's public `fit` with
  `num_epochs = 0` on one fixed synthetic construction table (64 rows of seeded random numbers with many distinct
  values per column and synthetic labels; no participant data). The type decision therefore cannot depend on any
  client's data. The single update of that call is discarded: the weights are then set to the seed's initial weights.
- The statistics of the model's own imputer and scaler are then set to the federated mean and standard deviation
  (missing value -> mean; then standard scaling), calculated from the fitting participants only. No label and no
  later measurement enters preprocessing.
- Checks in every job: every client reports the same input order, the same types (all continuous), the same
  architecture and weight shapes; the reference inputs transformed by every client are identical and equal to an
  independent calculation of (x - mean) / SD with missing values set to 0; the scoring copy passes the same check.

## Methods

- FedAvg: in each round the server sends the global weights; each client loads them, creates a new Adam optimizer,
  trains 2 epochs on its fitting data and returns weights and number of fitting assessments; the server takes the
  sample-weighted mean. Reported model: the global model.
- DCFed (thesis Algorithm 1, adaptations of the main study): reference inputs sent once; initial local training
  of at most 20 epochs with the native validation step (best epoch on the client's own inner participants); in each
  round 2 epochs on the fitting data, from round 2 joined with the returned reference examples and pseudo-labels;
  the client sends predictions, entropies, its performance value and its number of fitting assessments; the server
  rule is that of `server.py` (alpha 0.7, beta 0.3, threshold 0.5, 50% least uncertain kept). No weights are
  exchanged. Reported: mean of the 5 client models. The server-model variant (A7) is not part of this run.
- Benchmarks with the same network, seeds and grid: pooled training on all fitting data (up to 100 epochs,
  checked every 2 epochs) and local training without exchange (5 client models, up to 120 epochs, checked every 4).

## Grid, round limit, selection rule (fixed here, before scoring)

- Learning rates: 0.0001, 0.0003, 0.001, 0.003, 0.01 for every method and configuration (the grid of the main
  study plus one smaller value, because DCFed chose the smallest value of the old grid in every configuration).
- Round limit: 50 rounds of 2 local epochs. Seeds 1 to 5, matched across methods (client assignment, initial
  weights, batch order).
- Selection, on the inner participants only: for each method, configuration and learning rate, the AUROC on the
  pooled inner participants is calculated after every round (DCFed: mean of the 5 client models; rounds 1 to 50).
  The learning rate with the highest mean over seeds of the best-round AUROC is chosen; for each seed the round
  with the highest inner AUROC at that learning rate is the reported model. The benchmarks use the same rule with
  epochs in place of rounds.
- A job in which predictions are not finite or are constant is recorded as failed for that method, learning rate
  and seed, and is reported; it takes the value 0.5 in the selection and cannot be hidden.

## Reported

- Validation AUROC and AUPRC for every configuration and method at the selected models: mean of the 5 seed values
  (DCFed seed value = mean of its 5 client models), with 95% CIs from 2,000 bootstrap draws of whole validation
  participants (same draws everywhere); per-seed values and their range.
- Paired differences FedAvg minus DCFed per configuration, and the change when an input category is added
  (for example W+C against C), with CIs from the same draws. A difference is called detectable only when its
  95% CI excludes 0. No noninferiority margin is set.
- Fixed rounds: the same statistics after round 50 at the selected learning rate, without choice of round.
- Communication (payload bytes, serialisation of `comms.py`): one-off set-up (scaling statistics; reference inputs
  for DCFed), per round, total at 50 rounds and up to the selected round; a final broadcast of the FedAvg model is
  listed and included in the FedAvg totals. Matched byte budgets: for the budget of 1, 2, 5, 10 and 50 FedAvg
  rounds and for the budget of 50 DCFed rounds (each including set-up and, for FedAvg, the final broadcast), each
  method is represented by the round selected on the inner participants among the rounds it can complete within
  the budget; where a method cannot complete one round within a budget this is stated (FedAvg: untrained initial
  model; DCFed: client models after the initial local training).
- Pseudo-labels of DCFed (number retained, share positive, agreement with the hidden labels), per round.
- Verification per job: FedAvg clients load the weights sent, return different weights of identical shapes, the
  server mean equals an independent recomputation; DCFed sends no weights and trains on the returned
  pseudo-labels; native classes; preprocessing checks above.

## Statements that are not made

Five seeds on a reused validation cohort are not an independent or external validation. No test-set result is
produced. No statement that NN_TORCH is better or worse than the earlier perceptron is made from the earlier
test-set values; such a statement requires the matched perceptron run under this protocol (same data, selection
and evaluation), which is run separately and labelled as a comparison of local models.

## Differences from the pilot

Learning-rate grid in place of one value; up to 50 rounds with selection on the inner participants in place of 5
fixed rounds; construction on the synthetic table in place of the client's own data; all seven configurations;
benchmarks added. The wearable configuration is therefore run again. For description, the wearable runs at
learning rate 0.0003 are compared with the pilot for rounds 1 to 5 (they should be equal, because for the
wearable inputs both constructions give the same model).

## Deviations

None at the time of writing.

### Notes added after the run (2026-12-10)

- No rule above was changed after results were seen.
- Check against the pilot: the wearable runs at learning rate 0.0003 did not reproduce the pilot's predictions exactly at
  round 5, as this protocol expected. The AUROC values were close (FedAvg 0.686, 0.673, 0.682, 0.685, 0.681 here against
  0.687, 0.675, 0.680, 0.685, 0.682 in the pilot; DCFed 0.643, 0.634, 0.639, 0.637, 0.645 against 0.641, 0.639, 0.627,
  0.630, 0.640), but single predictions differed. The only difference in code is that the model object is constructed on
  the synthetic table and not on the client's data; the cause of the numerical difference was not traced. The pilot
  outputs are kept unchanged, and the full run, not the pilot, is the source of every reported value.
- Ten method runs gave constant predictions at some step, all at learning rate 0.01 (5 local-training runs, 4 DCFed runs and 1 pooled run,
  in W+C, W+Q and W+C+Q); they are listed in REPORT.md and none is at a selected learning rate.
- The matched byte budget equal to 50 DCFed rounds is smaller than the cost of one FedAvg round with its set-up and
  final broadcast in every configuration, so FedAvg is represented there by its untrained initial model. This is
  reported as "not feasible for FedAvg" and not as a performance result.
- Matched perceptron run (`agp_mlp.py`, `results_mlp.json`, `model_comparison.json`): completed for all 175 jobs.

