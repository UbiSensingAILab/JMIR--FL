"""Exploratory federated follow-ups for the primary outcome with wearable inputs
(protocol: results/psyche_fl/followups/PROTOCOL.md, experiments 2 and 3).

  client grouping   FedAvg and DCFed with random clients (assignment of the main study) and with 5 age-based
                    simulated clients (participants ordered by birth year, 5 groups of equal size)
  pseudo-labels     standard DCFed against one variant that keeps the reference examples with a confident
                    aggregated prediction, max(p, 1 - p) >= 0.80 (random clients)

Round and learning rate are chosen on 20% of the training participants, held out of model fitting. Results are
given for the validation participants of the main study. Test participants are never read.

Usage:  python fed_followups.py            run and evaluate
        python fed_followups.py --eval     evaluate saved runs only
Research data (PSYCHE-D; REB25-1587_MOD1 handling): participant-level files stay under research_datasets/.
"""
from __future__ import annotations
import json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from config import S, OUTCOME, BASE_PRIVATE, ROOT
import partition as P, model as M, fedavg, dcfed
from comms import payload
from data_loading import load_table
from metrics import auroc, auprc, ci
from run_experiments import dataset
from server import Client, Server

assert OUTCOME == "phq10"
PRIV = BASE_PRIVATE / "followups" / "federated"
OUT = ROOT / "results" / "psyche_fl" / "followups" / "federated"
RUNS = PRIV / "runs"
CACHE = PRIV / "exp_dataset.pkl"
INNER_FRAC, INNER_SEED, N_BOOT, CONF = 0.20, S.split_seed + 30, 2000, 0.80
ARMS = [("random", "fedavg"), ("random", "dcfed"), ("random", "dcfed_conf"), ("age", "fedavg"), ("age", "dcfed")]


class ConfidenceServer(Server):
    """Variant of the selection rule only: keep the reference examples whose aggregated prediction is confident."""
    def aggregate_predictions(self, P_, U, perf, sizes):
        Phat, labels, _, W, Ubar = super().aggregate_predictions(P_, U, perf, sizes)
        keep = np.flatnonzero(np.maximum(Phat, 1 - Phat) >= CONF).astype(np.int32)
        return Phat, labels, keep, W, Ubar


def groups(e, assignment, seed):
    """5 lists of training participants. random: assignment of the main study; age: equal-sized birth-year groups."""
    if assignment == "random": return P.assign_clients(e["train"], seed)
    return [np.sort(g) for g in e["age_groups"]]


def build() -> dict:
    d = dataset(); coh, split = d["cohort"], d["split"]
    assert (coh.y == (coh.phq9_score_end >= S.phq9_cutoff)).all()        # primary outcome
    keep = coh.pid.isin(set(split["train"]) | set(split["val"]) | set(split["public"])).to_numpy()    # test participants are dropped here
    c = coh[keep].reset_index(drop=True); X = d["W"][keep].reset_index(drop=True)
    assert X.shape[1] == 111 and not any("phq" in n.lower() or "birth" in n.lower() for n in X.columns)
    assert not set(c.pid) & set(split["test"])
    tp = c[c.pid.isin(set(split["train"]))].groupby("pid").y.max()
    fit, inner = train_test_split(tp.index.to_numpy(), test_size=INNER_FRAC, random_state=INNER_SEED, stratify=tp.to_numpy())
    by = load_table().groupby("pid").birthyear.first().reindex(split["train"])
    order = np.lexsort((by.index.to_numpy(), by.fillna(np.inf).to_numpy()))                 # birth year, then participant code; missing last
    age_groups = [by.index.to_numpy()[g] for g in np.array_split(order, S.n_clients)]
    e = {"cohort": c, "X": X.to_numpy(float), "train": split["train"], "val": split["val"], "public": split["public"],
         "fit": np.sort(fit), "inner": np.sort(inner), "age_groups": age_groups,
         "birthyear": by.to_dict(), "n_missing_birthyear": int(by.isna().sum())}
    return e


def client_table(e) -> dict:
    """Counts and prevalence per client, written before training."""
    coh = e["cohort"]; y = coh.y.to_numpy(); fit, inner = set(e["fit"]), set(e["inner"]); out = {}
    for name, seed in (("random_seed1", 1), ("age", None)):
        g = groups(e, "random" if seed else "age", seed or 0); rows_ = []
        for i, pids in enumerate(g):
            rf = P.rows_of(coh, [p for p in pids if p in fit]); ri = P.rows_of(coh, [p for p in pids if p in inner])
            b = [e["birthyear"][p] for p in pids if e["birthyear"][p] == e["birthyear"][p]]
            rows_.append({"client": i + 1, "participants_fitting": int(sum(p in fit for p in pids)), "visits_fitting": int(len(rf)),
                          "positive_fitting": int(y[rf].sum()), "prevalence_fitting": float(y[rf].mean()),
                          "participants_held_out": int(sum(p in inner for p in pids)), "visits_held_out": int(len(ri)),
                          "prevalence_held_out": float(y[ri].mean()), "birth_year_min": float(min(b)), "birth_year_max": float(max(b))})
        out[name] = rows_
    return out


def load_exp(): return pickle.loads(CACHE.read_bytes())
def tag(a, lr, seed): return f"{a}_lr{lr}_s{seed}"


def job(args):
    assignment, lr, seed = args
    torch.set_num_threads(1)
    e = load_exp(); coh, X = e["cohort"], e["X"]; y = coh.y.to_numpy(); n_in = X.shape[1]
    fit, inner = set(e["fit"]), set(e["inner"]); g = groups(e, assignment, seed)

    def fresh():
        cl = []
        for i, pids in enumerate(g):
            rf = P.rows_of(coh, [p for p in pids if p in fit]); ri = P.rows_of(coh, [p for p in pids if p in inner])
            cl.append(Client(i, X[rf], y[rf], X[ri], y[ri], seed))
        stats = [c.statistics() for c in cl]
        mean, sd = Server(n_in, seed, lr).combine_statistics(stats)
        setup = []
        for c, s in zip(cl, stats):
            setup.append((len(payload(*s)), len(payload(mean, sd)))); c.scale(mean, sd)
        return cl, mean, sd, setup

    cl, mean, sd, setup = fresh()
    Z = np.nan_to_num((X - mean) / sd)
    r_in, r_val, r_pub = P.rows_of(coh, e["inner"]), P.rows_of(coh, e["val"]), P.rows_of(coh, e["public"])
    store = {}

    def evaluate(pred, key):
        store.setdefault(key, ([], []))[0].append(pred(Z[r_in]).astype(np.float32)); store[key][1].append(pred(Z[r_val]).astype(np.float32))
        return {}

    out, log = {}, {"assignment": assignment, "lr": lr, "seed": seed, "client_rows": [int(len(c.y)) for c in cl]}
    t0 = time.perf_counter()
    fa = fedavg.run(cl, {"n_in": n_in}, lr, seed, setup, evaluate)
    out["fedavg_inner"], out["fedavg_val"] = np.array(store["fedavg"][0])[:, None], np.array(store["fedavg"][1])[:, None]   # [rounds, 1, rows]
    log["fedavg"] = {"comms": fa["comms"], "n_parameters": fa["n_parameters"]}
    ctx = {"n_in": n_in, "Xref_raw": X[r_pub], "mean": mean, "sd": sd}
    variants = [("dcfed", Server)] + ([("dcfed_conf", ConfidenceServer)] if assignment == "random" else [])
    for name, server_cls in variants:
        store.clear(); cl, *_ = fresh()
        dcfed.Server = server_cls                                 # the only difference between the two DCFed runs
        dc = dcfed.run(cl, ctx, lr, seed, setup, evaluate, audit_labels=y[r_pub])
        dcfed.Server = Server
        for j, part in ((0, "inner"), (1, "val")):
            out[f"{name}_{part}"] = np.array([store[f"dcfed_c{i}"][j] for i in range(S.n_clients)]).transpose(1, 0, 2)       # [rounds, clients, rows]
        log[name] = {"comms": dc["comms"], "audits": dc["audits"], "n_reference": dc["n_reference"]}
    log["seconds"] = time.perf_counter() - t0
    np.savez_compressed(RUNS / f"{tag(assignment, lr, seed)}.npz", **out)
    (RUNS / f"{tag(assignment, lr, seed)}.json").write_text(json.dumps(log, default=lambda o: None).replace("NaN", "null"))
    return assignment, lr, seed, log["seconds"]


def evaluate() -> dict:
    e = load_exp(); coh = e["cohort"]; y_all = coh.y.to_numpy(); pid_all = coh.pid.to_numpy()
    r_in, r_val = P.rows_of(coh, e["inner"]), P.rows_of(coh, e["val"])
    yi, yv, pv = y_all[r_in], y_all[r_val], pid_all[r_val]
    chosen, selinfo, logs = {}, {}, {}
    for a, m in ARMS:
        best = {}
        for lr in S.lr_grid:                                      # choice on the held-out training participants only
            sc = np.array([[np.mean([auroc(yi, p.astype(np.float64)) for p in rnd]) for rnd in np.load(RUNS / f"{tag(a, lr, s)}.npz")[f"{m}_inner"]]
                           for s in S.seeds])                     # [seeds, rounds], mean over the models of a run
            best[lr] = (float(sc.max(1).mean()), sc.argmax(1))
        lr = max(best, key=lambda k: best[k][0]); rounds = best[lr][1]
        chosen[(a, m)] = np.vstack([np.load(RUNS / f"{tag(a, lr, s)}.npz")[f"{m}_val"][r].astype(np.float64) for s, r in zip(S.seeds, rounds)])
        selinfo[f"{a}/{m}"] = {"lr": lr, "rounds": (rounds + 1).tolist(), "held_out_auroc_by_lr": {str(k): v[0] for k, v in best.items()}}
        logs[(a, m)] = [json.loads((RUNS / f"{tag(a, lr, s)}.json").read_text())[m] for s in S.seeds]
    by = [np.flatnonzero(pv == u) for u in np.unique(pv)]
    rng = np.random.default_rng(S.split_seed)
    draws = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]) for _ in range(N_BOOT)]
    fns = (("auroc", auroc), ("auprc", auprc))
    pt = {k: {m: float(np.mean([fn(yv, p) for p in V])) for m, fn in fns} for k, V in chosen.items()}
    bs = {k: {m: np.array([np.mean([fn(yv[d], p[d]) for p in V]) for d in draws]) for m, fn in fns} for k, V in chosen.items()}
    res = {"validation": {"participants": int(len(by)), "visits": int(len(yv)), "positive_visits": int(yv.sum()), "prevalence": float(yv.mean())},
           "fitting": {"participants": int(len(e["fit"])), "visits": int(len(P.rows_of(coh, e["fit"])))},
           "held_out_for_selection": {"participants": int(len(e["inner"])), "visits": int(len(r_in)), "prevalence": float(yi.mean())},
           "reference_set": {"participants": int(len(e["public"])), "visits": int(len(P.rows_of(coh, e["public"])))},
           "arms": {}, "selection": selinfo, "clients": client_table(e), "n_missing_birthyear": e["n_missing_birthyear"],
           "confidence_threshold": CONF, "n_boot": N_BOOT}
    for (a, m) in ARMS:
        k = (a, m); cm = [l["comms"] for l in logs[k]]; rounds = selinfo[f"{a}/{m}"]["rounds"]
        res["arms"][f"{a}/{m}"] = {"n_models": int(len(chosen[k])), **pt[k], **{f"{x}_ci": ci(bs[k][x]) for x in ("auroc", "auprc")},
                                   "bytes_50_rounds_mean": float(np.mean([c["total_bytes"] for c in cm])),
                                   "bytes_to_selected_round_mean": float(np.mean([c["per_round"]["cumulative"][r] for c, r in zip(cm, rounds)])),
                                   "setup_bytes": float(np.mean([c["setup_bytes"] for c in cm]))}

    def diff(k1, k2): return {x: {"diff": pt[k1][x] - pt[k2][x], "ci": ci(bs[k1][x] - bs[k2][x])} for x in ("auroc", "auprc")}
    res["differences"] = {
        "random: dcfed minus fedavg": diff(("random", "dcfed"), ("random", "fedavg")),
        "age: dcfed minus fedavg": diff(("age", "dcfed"), ("age", "fedavg")),
        "fedavg: age minus random": diff(("age", "fedavg"), ("random", "fedavg")),
        "dcfed: age minus random": diff(("age", "dcfed"), ("random", "dcfed")),
        "change of the dcfed minus fedavg difference (age minus random)": {
            x: {"diff": (pt[("age", "dcfed")][x] - pt[("age", "fedavg")][x]) - (pt[("random", "dcfed")][x] - pt[("random", "fedavg")][x]),
                "ci": ci((bs[("age", "dcfed")][x] - bs[("age", "fedavg")][x]) - (bs[("random", "dcfed")][x] - bs[("random", "fedavg")][x]))} for x in ("auroc", "auprc")},
        "random: dcfed confidence variant minus standard dcfed": diff(("random", "dcfed_conf"), ("random", "dcfed"))}
    # pseudo-labels at the selected learning rates: retained number and share labelled positive, by round (mean of seeds)
    res["pseudo_labels"] = {}
    for k in (("random", "dcfed"), ("random", "dcfed_conf"), ("age", "dcfed")):
        A = [l["audits"] for l in logs[k]]
        def col(name): return np.array([[np.nan if a.get(name) is None else a[name] for a in run] for run in A], float)
        nr, sp, tp_ = col("n_retained"), col("share_positive_retained"), col("true_prevalence_retained")
        with np.errstate(all="ignore"):
            res["pseudo_labels"]["/".join(k)] = {
                "n_reference": logs[k][0]["n_reference"], "retained_mean_over_rounds": float(nr.mean()), "retained_min": float(nr.min()), "retained_max": float(nr.max()),
                "retained_round_1": float(nr[:, 0].mean()), "retained_round_50": float(nr[:, -1].mean()),
                "rounds_with_none_retained_share": float((nr == 0).mean()),
                "share_labelled_positive_mean": float(np.nansum(sp * nr) / nr.sum()) if nr.sum() else None,
                "true_share_positive_among_retained": float(np.nansum(tp_ * nr) / nr.sum()) if nr.sum() else None,
                "true_prevalence_reference": float(col("true_prevalence_reference").mean()),
                "retained_by_round": nr.mean(0).tolist(), "share_labelled_positive_by_round": np.nanmean(sp, 0).tolist()}
    return res


def report(res) -> str:
    f = lambda v, c: f"{v:.3f} ({c[0]:.3f}-{c[1]:.3f})"; g = lambda d: f"{d['diff']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})"
    v = res["validation"]
    L = ["# Federated follow-ups, primary outcome (PHQ-9 >= 10 at T + 3 months), wearable inputs (exploratory)", "",
         f"Validation: {v['participants']} participants, {v['visits']} visits, {v['positive_visits']} positive ({v['prevalence']:.1%}). "
         f"Fitting: {res['fitting']['participants']} participants; held out for selection: {res['held_out_for_selection']['participants']}; reference set: {res['reference_set']['participants']}.", "",
         "| Clients | Method | AUROC (95% CI) | AUPRC (95% CI) | Learning rate | MB to the selected round | MB, 50 rounds |", "|---|---|---|---|---|---|---|"]
    for k, a in res["arms"].items():
        L.append(f"| {k.split('/')[0]} | {k.split('/')[1]} | {f(a['auroc'], a['auroc_ci'])} | {f(a['auprc'], a['auprc_ci'])} | {res['selection'][k]['lr']} | {a['bytes_to_selected_round_mean'] / 1e6:.2f} | {a['bytes_50_rounds_mean'] / 1e6:.2f} |")
    L += ["", "| Paired difference | AUROC (95% CI) | AUPRC (95% CI) |", "|---|---|---|"]
    for k, d in res["differences"].items(): L.append(f"| {k} | {g(d['auroc'])} | {g(d['auprc'])} |")
    L += ["", "| Pseudo-labels | Reference examples | Retained per round, mean (min-max) | Labelled positive among retained | Truly positive among retained | Truly positive in the reference set |", "|---|---|---|---|---|---|"]
    pc = lambda x: "none retained" if x is None else f"{x:.1%}"
    for k, p in res["pseudo_labels"].items():
        L.append(f"| {k} | {p['n_reference']} | {p['retained_mean_over_rounds']:.1f} ({p['retained_min']:.0f}-{p['retained_max']:.0f}) | {pc(p['share_labelled_positive_mean'])} | {pc(p['true_share_positive_among_retained'])} | {p['true_prevalence_reference']:.1%} |")
    for name, rows_ in res["clients"].items():
        L += ["", f"Clients, {name}:", "", "| Client | Fitting participants | Fitting visits | Positive | Prevalence | Held-out participants | Birth years |", "|---|---|---|---|---|---|---|"]
        for r in rows_:
            L.append(f"| {r['client']} | {r['participants_fitting']} | {r['visits_fitting']} | {r['positive_fitting']} | {r['prevalence_fitting']:.1%} | {r['participants_held_out']} | {r['birth_year_min']:.0f}-{r['birth_year_max']:.0f} |")
    return "\n".join(L) + "\n"


def main():
    for p in (PRIV, RUNS, OUT): p.mkdir(parents=True, exist_ok=True)
    if "--eval" not in sys.argv:
        e = build(); CACHE.write_bytes(pickle.dumps(e))
        (OUT / "clients_before_training.json").write_text(json.dumps({"clients": client_table(e), "n_missing_birthyear": e["n_missing_birthyear"]}, indent=1))
        jobs = [(a, lr, s) for a in ("random", "age") for lr in S.lr_grid for s in S.seeds]
        jobs = [j for j in jobs if not (RUNS / f"{tag(*j)}.json").exists()]
        print(len(jobs), "jobs", flush=True)
        with ProcessPoolExecutor(max_workers=6) as ex:
            for i, r in enumerate(ex.map(job, jobs), 1): print(i, *r[:3], f"{r[3]:.0f}s", flush=True)
    res = evaluate()
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "REPORT.md").write_text(report(res)); print(report(res))


if __name__ == "__main__":
    main()
