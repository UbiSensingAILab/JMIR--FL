"""Full run: FedAvg and DCFed with native AutoGluon NN_TORCH clients, seven input configurations (AutoGluon environment).

Protocol: results/psyche_fl/autogluon_primary/PROTOCOL.md (written before any model of this run was trained).

One job = one (configuration, learning rate, seed). On identical clients, data and initial weights it runs
  FedAvg       global model, weights exchanged                         predictions after rounds 0..50
  DCFed        5 client models, predictions and pseudo-labels exchanged predictions after rounds 0..50
  pooled       one model on all fitting data (benchmark)               predictions every 2 epochs up to 100
  local        5 client models without exchange (benchmark)            predictions every 4 epochs up to 120
and stores the predictions for the inner participants (selection) and the validation participants (results).
No metric of the validation participants is calculated here; selection and statistics are in agp_eval.py.

Usage (from scripts/psyche_fl):
  python agp_prepare.py                                    data file and audits (study Python)
  ../../.venv-autogluon/bin/python agp_run.py --smoke      one job with 2 rounds, nothing kept
  ../../.venv-autogluon/bin/python agp_run.py              all jobs (resumes: finished jobs are skipped)
Research data (PSYCHE-D; REB25-1587_MOD1 handling): participant-level files stay under research_datasets/.
"""
from __future__ import annotations
import copy, hashlib, json, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
import autogluon.tabular as agt
from config import S, BASE_PRIVATE, ROOT, CONFIGS
import model as M
from comms import Monitor, payload
from fedavg import _decode
from server import Server, entropy, iou
from ag_fed_native import HP, initial_weights, sha
from agp_native import SchemaClient

assert agt.__version__ == "1.6.3", agt.__version__


def _no_mlp(*a, **k): raise RuntimeError("the hand-written MLP must not be built in this run")
M.build_model = _no_mlp

SMOKE = "--smoke" in sys.argv
LR_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01)
ROUNDS = 2 if SMOKE else 50
WARMUP = 2 if SMOKE else S.dcfed_initial_epochs                       # 20
POOLED_STEPS, LOCAL_STEPS, LOCAL_EVERY = (2, 2, 4) if SMOKE else (50, 30, 4)     # pooled: 50 x 2 epochs; local: 30 x 4 epochs
PRIV = BASE_PRIVATE / "autogluon_primary"
OUT = ROOT / "results" / "psyche_fl" / "autogluon_primary"
RUNS, LOGS, WORK = PRIV / "runs", OUT / "logs", PRIV / "work"
RULE = Server.__new__(Server); RULE.seconds = 0.0                      # the study's server rules, without its MLP
torch.set_num_threads(1)
_D = None


def data():
    global _D
    if _D is None: _D = dict(np.load(PRIV / "data.npz"))
    return _D


def tag(cfg, lr, seed): return f"{cfg.replace('+', '')}_lr{lr}_s{seed}"
def ok(p): return bool(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 and len(np.unique(p)) > 1)


def job(args):
    cfg, lr, seed = args; t_job = time.perf_counter(); D = data()
    X = np.hstack([D[f"X_{b}"] for b in CONFIGS[cfg]]); names = [f"{b.lower()}{j:03d}" for b in CONFIGS[cfg] for j in range(D[f"X_{b}"].shape[1])]
    y, part, cl_of = D["y"], D["part"], D[f"client_s{seed}"]; n_in = X.shape[1]
    r_ref = np.flatnonzero(part == 2); r_score = np.r_[np.flatnonzero(part == 1), np.flatnonzero(part == 3)]      # inner rows, then validation rows
    Xscore = pd.DataFrame(X[r_score], columns=names); Xref = X[r_ref]
    work = WORK / tag(cfg, lr, seed)
    rng = np.random.default_rng(0); probe = rng.normal(size=(16, n_in)) * 50 + 20; probe[rng.random(probe.shape) < 0.2] = np.nan
    probe = pd.DataFrame(probe, columns=names)
    log = {"config": cfg, "lr": lr, "seed": seed, "n_inputs": n_in, "rounds": ROUNDS, "autogluon": agt.__version__}

    def make(method, pooled=False):
        """New clients with identical data for every method; scaling statistics from the fitting rows only."""
        groups = [(np.flatnonzero((part == 0)), np.flatnonzero(part == 1))] if pooled else \
                 [(np.flatnonzero((cl_of == i) & (part == 0)), np.flatnonzero((cl_of == i) & (part == 1))) for i in range(S.n_clients)]
        cl = [SchemaClient(i, X[rf], y[rf], X[ro], y[ro], names, str(work / method / f"client{i + 1}"), seed) for i, (rf, ro) in enumerate(groups)]
        stats = [c.statistics() for c in cl]; mean, sd = RULE.combine_statistics(stats)
        setup = [(len(payload(*s)), len(payload(mean, sd))) for s in stats]
        for c in cl: c.build(mean, sd, lr)
        desc = [c.describe(probe) for c in cl]
        assert all(x == desc[0] for x in desc), "clients disagree on input order, types, architecture or preprocessing"
        ref_t = [c.transformed(pd.DataFrame(Xref, columns=names)) for c in cl]                               # reference inputs as every client's network receives them
        indep = np.nan_to_num((Xref - mean) / sd)                                                           # independent calculation
        gap = max(float(np.abs(t - indep).max()) for t in ref_t)
        assert all(np.array_equal(t, ref_t[0]) for t in ref_t) and gap < 1e-9, gap
        return cl, setup, desc[0], {"clients_identical_on_reference_inputs": True, "max_abs_gap_to_independent_scaling": gap, "mean_sha": sha([mean]), "sd_sha": sha([sd])}

    # ------------------------------------------------------------------------------------------------ FedAvg
    t0 = time.perf_counter(); cl, setup, desc, prep = make("fedavg"); mon = Monitor(len(cl))
    for c, (up, down) in zip(cl, setup):
        mon.rows.append((0, c.cid, "up", "scaling statistics", up)); mon.rows.append((0, c.cid, "down", "scaling statistics", down))
    gw = initial_weights(desc["architecture"], seed); n_par = int(sum(w.size for w in gw)); w0 = sha(gw)
    assert [list(w.shape) for w in gw] == desc["shapes"] and desc["types"]["continuous"] == n_in and desc["architecture"]["vector_dims"] == n_in
    holder = copy.deepcopy(cl[0].model)                                # native model object that holds the global weights for scoring
    assert sha([np.asarray(holder.processor.transform(holder.preprocess(probe)), np.float64)]) == desc["preprocessing_sha"]

    def score_global(w):
        holder.model.load_state_dict({k: torch.from_numpy(a) for k, a in zip(holder.model.state_dict(), w)})
        return np.asarray(holder.predict_proba(Xscore), np.float32)
    P_fa = [score_global(gw)]; chk = {"loaded_equals_sent": True, "trained_from_loaded": True, "returned_differs": True, "bytes_as_expected": True, "max_gap_server_mean": 0.0,
                                      "distinct_returned_weights_min": 5, "weight_shapes_identical": True}
    for r in range(1, ROUNDS + 1):
        received, sizes, shas = [], [], []; sg = sha(gw)
        for c in cl:
            msg = mon.send(r, c.cid, "down", "global model weights", *gw)
            c.set_weights(_decode(msg, gw)); got = sha(c.get_weights())
            c.new_optimizer(); t = c.train(S.epochs_per_round, r)
            lw = c.get_weights(); up = mon.send(r, c.cid, "up", "local model weights", *lw, np.int32(len(c.y)))
            received.append(_decode(up, gw)); sizes.append(len(c.y)); shas.append(sha(lw))
            chk["loaded_equals_sent"] &= got == sg; chk["trained_from_loaded"] &= t["weights_before"] == sg; chk["returned_differs"] &= t["weights_after"] != sg
            chk["bytes_as_expected"] &= len(msg) == 4 * n_par and len(up) == 4 * n_par + 4
            chk["weight_shapes_identical"] &= [list(a.shape) for a in lw] == desc["shapes"]
        p = np.asarray(sizes, np.float64); p /= p.sum()                 # rule of server.Server.aggregate_weights
        new = [sum(pi * w[k].astype(np.float64) for pi, w in zip(p, received)).astype(np.float32) for k in range(len(gw))]
        flat = np.stack([np.concatenate([a.ravel() for a in w]).astype(np.float64) for w in received])
        chk["max_gap_server_mean"] = max(chk["max_gap_server_mean"], float(np.abs(np.concatenate([a.ravel() for a in new]) - np.average(flat, axis=0, weights=sizes)).max()))
        chk["distinct_returned_weights_min"] = min(chk["distinct_returned_weights_min"], len(set(shas)))
        gw = new; P_fa.append(score_global(gw))
    for c in cl: mon.send(ROUNDS, c.cid, "down", "final global model weights", *gw)
    assert chk["loaded_equals_sent"] and chk["trained_from_loaded"] and chk["bytes_as_expected"] and chk["weight_shapes_identical"] and chk["max_gap_server_mean"] < 1e-6
    P_fa = np.array(P_fa)
    log["fedavg"] = {"comms": mon.summary(ROUNDS), "checks": chk, "n_parameters": n_par, "initial_weights": w0, "preprocessing": prep,
                     "weight_messages": int(sum("weights" in x[3] for x in mon.rows)), "valid_predictions_by_round": [ok(p) for p in P_fa],
                     "bytes_final_broadcast": int(sum(x[4] for x in mon.rows if x[3].startswith("final"))), "seconds": time.perf_counter() - t0,
                     "local_training_rows": [int(len(c.y)) for c in cl]}
    log["model"] = {k: desc[k] for k in ("class", "network", "types", "architecture", "shapes", "input_order_sha")}; desc_fa = desc

    # ------------------------------------------------------------------------------------------------ DCFed
    t0 = time.perf_counter(); cl, setup, desc, prep = make("dcfed"); mon = Monitor(len(cl)); n_ref = len(Xref); y_audit = y[r_ref]
    assert desc == desc_fa                                                                              # same model setup for both methods
    for c, (up, down) in zip(cl, setup):
        mon.rows.append((0, c.cid, "up", "scaling statistics", up)); mon.rows.append((0, c.cid, "down", "scaling statistics", down))
    kept_epochs = []
    for c in cl:
        msg = mon.send(0, c.cid, "down", "reference set features", Xref.astype(np.float32))
        c.receive_reference(np.frombuffer(msg, dtype=np.float32).reshape(Xref.shape))
        c.set_weights(initial_weights(desc["architecture"], seed)); c.new_optimizer(); assert sha(c.get_weights()) == w0
        kept_epochs.append(c.train(WARMUP, 0, own_validation=True)["epoch_kept"])                       # stopping signal: the client's own inner participants
    score = lambda: np.array([np.asarray(c.model.predict_proba(Xscore), np.float32) for c in cl])
    P_dc = [score()]; audits = []; pseudo = {}
    chk = {"bytes_as_expected": True, "client_models_differ_every_round": True, "trained_on_returned_pseudo_labels": True, "rows_as_expected": True, "reference_predictions_valid": True}
    for t in range(1, ROUNDS + 1):
        P_, U, perf, sizes, shas = [], [], [], [], []
        for c in cl:
            extra = None
            if t > 1:
                keep, lab = pseudo[c.cid]; extra = (c.X_ref.iloc[keep], lab)
            tr = c.train(S.epochs_per_round, t, extra=extra)
            p = c.predict(c.X_ref); u = entropy(p); v = iou(c.y_own, c.predict(c.X_own))                # performance value: the client's own inner participants
            msg = mon.send(t, c.cid, "up", "predictions, uncertainties, performance, size", p.astype(np.float32), u.astype(np.float32), np.float32(v), np.int32(len(c.y)))
            buf = np.frombuffer(msg[: 8 * n_ref], dtype=np.float32)
            P_.append(buf[:n_ref].astype(np.float64)); U.append(buf[n_ref:].astype(np.float64)); perf.append(v); sizes.append(len(c.y)); shas.append(tr["weights_after"])
            chk["bytes_as_expected"] &= len(msg) == 8 * n_ref + 8; chk["reference_predictions_valid"] &= ok(p)
            if t > 1:
                chk["trained_on_returned_pseudo_labels"] &= bool(tr.get("pseudo_labels_in_training_data", len(pseudo[c.cid][1]) == 0))
                chk["rows_as_expected"] &= tr["rows_trained"] == tr["rows_fitting"] + len(pseudo[c.cid][1])
        Phat, labels, keep, W, Ubar = RULE.aggregate_predictions(np.array(P_), np.array(U), perf, sizes)
        for c in cl:
            msg = mon.send(t, c.cid, "down", "retained indices and pseudo-labels", keep, labels[keep]); k = len(msg) // 5
            pseudo[c.cid] = (np.frombuffer(msg[: 4 * k], dtype=np.int32).copy(), np.frombuffer(msg[4 * k:], dtype=np.uint8).astype(np.int64))
            assert np.array_equal(pseudo[c.cid][0], keep) and np.array_equal(pseudo[c.cid][1], labels[keep])
        chk["client_models_differ_every_round"] &= len(set(shas)) == len(cl)
        lk, yk = labels[keep], y_audit[keep]
        audits.append({"round": t, "n_retained": int(len(keep)), "pseudo_positive": int(lk.sum()), "true_positive_retained": int(yk.sum()), "agree": int((lk == yk).sum()),
                       "true_positive_labelled_positive": int(((lk == 1) & (yk == 1)).sum()), "client_iou": [float(x) for x in perf], "client_weights": W.tolist()})
        P_dc.append(score())
    assert not any("weight" in row[3] for row in mon.rows) and chk["bytes_as_expected"] and chk["rows_as_expected"] and chk["trained_on_returned_pseudo_labels"]
    P_dc = np.array(P_dc)
    log["dcfed"] = {"comms": mon.summary(ROUNDS), "checks": chk, "audits": audits, "n_reference": n_ref, "reference_positive_hidden": int(y_audit.sum()), "warm_up_epochs_kept": kept_epochs,
                    "weight_messages": 0, "message_types": sorted({x[3] for x in mon.rows}), "preprocessing": prep, "seconds": time.perf_counter() - t0,
                    "valid_predictions_by_round": [bool(all(ok(p) for p in rnd)) for rnd in P_dc]}

    # ------------------------------------------------------------------------------------------------ benchmarks
    t0 = time.perf_counter(); cl, _, desc, _ = make("pooled", pooled=True)
    assert {k: v for k, v in desc.items() if k != "preprocessing_sha"} == {k: v for k, v in desc_fa.items() if k != "preprocessing_sha"}   # statistics from one pool: equal up to rounding
    c = cl[0]; c.set_weights(initial_weights(desc["architecture"], seed)); c.new_optimizer(); P_po = []
    for e in range(1, POOLED_STEPS + 1):
        c.train(2, e); P_po.append(np.asarray(c.model.predict_proba(Xscore), np.float32))
    log["pooled"] = {"epochs_per_step": 2, "steps": POOLED_STEPS, "seconds": time.perf_counter() - t0, "fitting_rows": int(len(c.y))}
    t0 = time.perf_counter(); cl, _, desc, _ = make("local"); assert desc == desc_fa
    for c in cl: c.set_weights(initial_weights(desc["architecture"], seed)); c.new_optimizer()
    P_lo = []
    for e in range(1, LOCAL_STEPS + 1):
        for c in cl: c.train(LOCAL_EVERY, e)
        P_lo.append(score_local(cl, Xscore))
    log["local"] = {"epochs_per_step": LOCAL_EVERY, "steps": LOCAL_STEPS, "seconds": time.perf_counter() - t0}
    log["n_inner_rows"] = int((part == 1).sum()); log["n_validation_rows"] = int((part == 3).sum()); log["job_seconds"] = time.perf_counter() - t_job
    shutil.rmtree(work, ignore_errors=True)
    if not SMOKE:
        np.savez_compressed(RUNS / f"{tag(cfg, lr, seed)}.npz", fedavg=P_fa, dcfed=P_dc, pooled=np.array(P_po), local=np.array(P_lo))
        (LOGS / f"{tag(cfg, lr, seed)}.json").write_text(json.dumps(log))
    return cfg, lr, seed, log["job_seconds"], log if SMOKE else None


def score_local(cl, Xscore): return np.array([np.asarray(c.model.predict_proba(Xscore), np.float32) for c in cl])


def main():
    for p in (RUNS, LOGS, WORK): p.mkdir(parents=True, exist_ok=True)
    audit = json.loads((OUT / "data_audit.json").read_text())
    assert audit["test_participants_in_data_file"] == 0 and hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest() == audit["sha256_data_file"]
    assert (OUT / "PROTOCOL.md").exists()
    if SMOKE:
        r = job(("W+C+Q", 0.001, 1)); lg = r[4]
        print(json.dumps({"seconds": r[3], "model": {k: lg["model"][k] for k in ("class", "network", "types")}, "n_parameters": lg["fedavg"]["n_parameters"],
                          "fedavg_checks": lg["fedavg"]["checks"], "dcfed_checks": lg["dcfed"]["checks"], "dcfed_messages": lg["dcfed"]["message_types"],
                          "preprocessing": lg["fedavg"]["preprocessing"], "fedavg_bytes": lg["fedavg"]["comms"]["by_message"], "dcfed_bytes": lg["dcfed"]["comms"]["by_message"]}, indent=1)); return
    (OUT / "settings.json").write_text(json.dumps({"lr_grid": LR_GRID, "rounds": ROUNDS, "epochs_per_round": S.epochs_per_round, "dcfed_warm_up_epochs_max": WARMUP, "seeds": list(S.seeds),
                                                    "configurations": list(CONFIGS), "hyperparameters": HP, "alpha": S.alpha, "beta": S.beta, "tau": S.tau, "top_k": S.top_k,
                                                    "pooled_epochs_max": 2 * POOLED_STEPS, "local_epochs_max": LOCAL_EVERY * LOCAL_STEPS, "autogluon": agt.__version__, "torch": torch.__version__}, indent=1))
    jobs = [(c, lr, s) for c in CONFIGS for lr in LR_GRID for s in S.seeds]
    jobs = [j for j in jobs if not (LOGS / f"{tag(*j)}.json").exists()]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1): print(i, *r[:3], f"{r[3]:.0f}s", flush=True)


if __name__ == "__main__":
    main()
