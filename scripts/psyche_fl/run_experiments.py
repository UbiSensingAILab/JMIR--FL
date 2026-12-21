"""Runs every input configuration with both federated methods, matched seeds and the same learning-rate grid.

Usage:  python run_experiments.py            all configurations, learning rates and seeds (parallel)
        python run_experiments.py --smoke    one quick job, to check the code path

For each (configuration, learning rate, seed) one job trains, on identical clients, data and initial weights:
Early stopping (same rule for every method): predictions on validation and test participants are stored after
every round; the reported model of a run is the one after the round with the best validation AUROC (chosen in
evaluation.py). Models trained without rounds keep the epoch with the best validation AUROC.
  FedAvg            global model (weight sharing)
  DCFed             one model per client (prediction sharing, original algorithm)
  DCFed + server    server model trained on the aggregated predictions (adaptation, same run as DCFed)
  Local only        one model per client, no exchange (reference)
  Centralised       one model on the pooled labelled training data (reference)
"""
from __future__ import annotations
import json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from config import S, CONFIGS, PRIVATE, RUNS, CKPT, LOGS, OUT
import features as F, partition as P, model as M, fedavg, dcfed
from comms import payload
from server import Client, Server

CACHE = PRIVATE / "dataset.pkl"


def dataset(force=False) -> dict:
    if CACHE.exists() and not force:
        return pickle.loads(CACHE.read_bytes())
    d = F.build_dataset(); d["split"] = P.fixed_split(d["cohort"])
    CACHE.write_bytes(pickle.dumps(d)); return d


def tag(cfg, lr, seed): return f"{cfg.replace('+', '')}_lr{lr}_s{seed}"


def make_clients(X, y, coh, split, seed):
    tr = P.assign_clients(split["train"], seed); va = P.assign_clients(split["val"], seed + 500)
    clients = []
    for i in range(S.n_clients):
        r, v = P.rows_of(coh, tr[i]), P.rows_of(coh, va[i])
        clients.append(Client(i, X[r], y[r], X[v], y[v], seed))
    return clients


def job(args):
    cfg, lr, seed, smoke = args
    torch.set_num_threads(1)
    d = dataset(); coh, split = d["cohort"], d["split"]
    X, names = F.assemble(d, CONFIGS[cfg]); y = coh.y.to_numpy()
    rows = {k: P.rows_of(coh, v) for k, v in split.items()}
    n_in = X.shape[1]
    if smoke: S.rounds, S.dcfed_initial_epochs = 3, 2

    def fresh():
        """New clients with identical data for every method; scaling statistics are exchanged once."""
        cl = make_clients(X, y, coh, split, seed)
        stats = [c.statistics() for c in cl]
        mean, sd = Server(n_in, seed, lr).combine_statistics(stats)
        setup = []
        for c, s in zip(cl, stats):
            setup.append((len(payload(*s)), len(payload(mean, sd)))); c.scale(mean, sd)
        return cl, mean, sd, setup

    cl, mean, sd, setup = fresh()
    Z = np.nan_to_num((X - mean) / sd)
    Zval, Ztest, yval, ytest = Z[rows["val"]], Z[rows["test"]], y[rows["val"]], y[rows["test"]]

    store = {}

    def evaluate(pred, key):
        """Scores a model on validation and test participants and keeps its predictions for this round."""
        pv, pt = pred(Zval), pred(Ztest)
        store.setdefault(key, ([], []))[0].append(pv.astype(np.float32)); store[key][1].append(pt.astype(np.float32))
        return {"val_auroc": float(roc_auc_score(yval, pv)), "test_auroc": float(roc_auc_score(ytest, pt))}

    ctx = {"n_in": n_in, "Xref_raw": X[rows["public"]], "mean": mean, "sd": sd}
    out, log = {}, {"config": cfg, "lr": lr, "seed": seed, "n_features": n_in, "n_train_rows": int(len(rows["train"])),
                    "n_reference_rows": int(len(rows["public"])), "client_rows": [int(len(c.y)) for c in cl]}
    t0 = time.perf_counter()

    fa = fedavg.run(cl, ctx, lr, seed, setup, evaluate)                  # predictions after every round: [rounds, rows]
    out["fedavg_val"], out["fedavg_test"] = np.array(store["fedavg"][0]), np.array(store["fedavg"][1])
    log["fedavg"] = {k: fa[k] for k in ("history", "comms", "timing", "n_parameters")}
    torch.save(fa["model"].state_dict(), CKPT / f"{tag(cfg, lr, seed)}_fedavg_last_round.pt")

    cl, *_ = fresh()
    dc = dcfed.run(cl, ctx, lr, seed, setup, evaluate, audit_labels=y[rows["public"]])
    for part, j in (("val", 0), ("test", 1)):                            # [rounds, clients, rows] and [rounds, rows]
        out[f"dcfed_{part}"] = np.array([store[f"dcfed_c{i}"][j] for i in range(S.n_clients)]).transpose(1, 0, 2)
        out[f"dcfed_server_{part}"] = np.array(store["dcfed_server"][j])
    log["dcfed"] = {k: dc[k] for k in ("history", "comms", "timing", "audits", "n_reference")}
    torch.save({"clients": [m.state_dict() for m in dc["client_models"]], "server": dc["server_model"].state_dict()},
               CKPT / f"{tag(cfg, lr, seed)}_dcfed_last_round.pt")

    cl, *_ = fresh()                                                     # reference: local models, no exchange
    max_ep = S.dcfed_initial_epochs + S.rounds * S.epochs_per_round; used = []
    for c in cl:
        c.new_model(n_in, seed, lr); c.train_seconds = 0.0
        used.append(c.fit_early(max_ep))
    out["local_val"] = np.array([M.predict(c.model, Zval) for c in cl])
    out["local_test"] = np.array([M.predict(c.model, Ztest) for c in cl])
    log["local"] = {"timing": {"local_training_seconds": float(sum(c.train_seconds for c in cl))}, "epochs_kept": used}

    cen = M.build_model(n_in, seed); opt = M.make_optimizer(cen, lr); rng = np.random.default_rng(seed)   # reference: pooled data
    best, dt, kept = -1.0, 0.0, 0
    for e in range(0, S.rounds * S.epochs_per_round, S.check_every_epochs):
        dt += M.train(cen, Z[rows["train"]], y[rows["train"]].astype(float), S.check_every_epochs, opt, rng)
        pv = M.predict(cen, Zval); a = roc_auc_score(yval, pv)
        if a > best: best, kept = a, e + S.check_every_epochs; out["central_val"], out["central_test"] = pv, M.predict(cen, Ztest)
    log["central"] = {"timing": {"training_seconds": float(dt)}, "epochs_kept": kept}
    log["job_seconds"] = time.perf_counter() - t0
    if not smoke:
        np.savez_compressed(RUNS / f"{tag(cfg, lr, seed)}.npz", **out)
        (LOGS / f"{tag(cfg, lr, seed)}.json").write_text(json.dumps(log))
    return cfg, lr, seed, log["fedavg"]["history"][-1], log["dcfed"]["history"][-1], log["job_seconds"]


def main():
    smoke = "--smoke" in sys.argv
    d = dataset(force=True)
    if smoke:
        print(job(("W+C+Q", 0.003, 1, True))); return
    S.dump(OUT / "settings.json")
    coh, split = d["cohort"], d["split"]
    (OUT / "cohort.json").write_text(json.dumps({
        "flow": d["flow"],
        "sets": {k: {"participants": int(len(v)), "assessments": int(len(P.rows_of(coh, v))),
                     "prevalence": float(coh.y.iloc[P.rows_of(coh, v)].mean())} for k, v in split.items()},
        "features": {b: int(d[b].shape[1]) for b in "WCQ"},
        "feature_names": {b: d[b].columns.tolist() for b in "WCQ"}}, indent=1))
    jobs = [(c, lr, s, False) for c in CONFIGS for lr in S.lr_grid for s in S.seeds]
    jobs = [j for j in jobs if not (LOGS / f"{tag(*j[:3])}.json").exists()]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(max_workers=7) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1):
            print(i, r[0], r[1], r[2], "FedAvg", round(r[3]["test_auroc"], 3), "DCFed", round(r[4]["test_auroc"], 3),
                  "server", round(r[4]["server_test_auroc"], 3), f"{r[5]:.0f}s", flush=True)


if __name__ == "__main__":
    main()
