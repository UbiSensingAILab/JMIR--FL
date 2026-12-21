"""Selection, statistics, communication and verification summary of the full native NN_TORCH run (study Python).

Protocol: results/psyche_fl/autogluon_primary/PROTOCOL.md. Selection (learning rate, round) uses the inner
participants only; the validation participants (reused cohort) are scored once, here, at the selected models.

Usage (from scripts/psyche_fl):  python agp_eval.py [mlp]     ("mlp": the matched perceptron run of agp_mlp.py)
Writes results.json, REPORT.md and tables/*.csv (aggregates only) under results/psyche_fl/autogluon_primary/.
"""
from __future__ import annotations
import csv, json, sys
import numpy as np
from scipy.stats import rankdata
from config import S, BASE_PRIVATE, ROOT, CONFIGS
from metrics import auroc, auprc

MLP = "mlp" in sys.argv
PRIV = BASE_PRIVATE / "autogluon_primary"
OUT = ROOT / "results" / "psyche_fl" / "autogluon_primary"
RUNS, LOGS = (PRIV / "runs_mlp", OUT / "logs_mlp") if MLP else (PRIV / "runs", OUT / "logs")
RES = OUT / ("results_mlp.json" if MLP else "results.json")
LR_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01); SEEDS = list(S.seeds); N_BOOT = 2000
METHODS = ("fedavg", "dcfed", "pooled", "local")
ADDED = [("Wearable", "W+C", "C"), ("Wearable", "W+Q", "Q"), ("Wearable", "W+C+Q", "C+Q"), ("Context", "W+C", "W"), ("Context", "C+Q", "Q"),
         ("Context", "W+C+Q", "W+Q"), ("Questionnaire", "W+Q", "W"), ("Questionnaire", "C+Q", "C"), ("Questionnaire", "W+C+Q", "W+C")]
tag = lambda cfg, lr, seed: f"{cfg.replace('+', '')}_lr{lr}_s{seed}"


def aurocs(y, P):
    """AUROC of every row of P (models x assessments)."""
    n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(P, axis=1)[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def valid(P): return np.isfinite(P).all(-1) & (P.max(-1) > P.min(-1))
def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
def est(point, boot): return {"estimate": float(point), "ci": ci(boot)}


def main():
    D = np.load(PRIV / "data.npz"); y, part, pidx = D["y"], D["part"], D["pidx"]
    y_in, y_va, pid_va = y[part == 1], y[part == 3], pidx[part == 3]; n_in = len(y_in)
    audit = json.loads((OUT / "data_audit.json").read_text())
    assert audit["test_participants_in_data_file"] == 0 and len(y_va) == audit["partitions"]["validation"]["assessments"]
    missing = [tag(c, lr, s) for c in CONFIGS for lr in LR_GRID for s in SEEDS if not (LOGS / f"{tag(c, lr, s)}.json").exists()]
    assert not missing, f"incomplete run: {len(missing)} jobs missing, for example {missing[:3]}"
    logs = {(c, lr, s): json.loads((LOGS / f"{tag(c, lr, s)}.json").read_text()) for c in CONFIGS for lr in LR_GRID for s in SEEDS}

    # ------------------------------------------------------------------ selection on the inner participants
    inner = {}; failed = []
    for (c, lr, s) in logs:
        z = np.load(RUNS / f"{tag(c, lr, s)}.npz")
        for m in METHODS:
            P = z[m][..., :n_in].astype(np.float64); shp = P.shape[:-1]; P2 = P.reshape(-1, n_in); v = valid(P2)
            a = np.where(v, aurocs(y_in, np.nan_to_num(P2)), 0.5).reshape(shp)
            bad = (~v).reshape(shp)
            if a.ndim == 2: a = a.mean(1); bad = bad.any(1)
            first = 1 if m in ("fedavg", "dcfed") else 0                      # index 0 of the federated methods = before round 1
            if bad[first:].any(): failed.append({"config": c, "method": m, "lr": lr, "seed": s, "steps_failed": int(bad[first:].sum())})
            inner[c, m, lr, s] = a
    sel = {}
    for c in CONFIGS:
        for m in METHODS:
            first = 1 if m in ("fedavg", "dcfed") else 0
            best = {lr: float(np.mean([inner[c, m, lr, s][first:].max() for s in SEEDS])) for lr in LR_GRID}
            lr = max(LR_GRID, key=lambda v: best[v])                           # ties: the smaller learning rate (first in the grid)
            sel[c, m] = {"lr": lr, "inner_auroc_by_lr": best, "step": {s: int(inner[c, m, lr, s][first:].argmax()) + first for s in SEEDS}}

    # ------------------------------------------------------------------ communication (identical for every seed and learning rate)
    comm = {}
    for c in CONFIGS:
        fa, dc = logs[c, LR_GRID[0], 1]["fedavg"], logs[c, LR_GRID[0], 1]["dcfed"]; R = logs[c, LR_GRID[0], 1]["rounds"]
        for lr in LR_GRID:
            for s in SEEDS: assert logs[c, lr, s]["fedavg"]["comms"]["by_message"] == fa["comms"]["by_message"] and logs[c, lr, s]["dcfed"]["comms"]["by_message"] == dc["comms"]["by_message"]
        bf, bd = fa["comms"]["by_message"], dc["comms"]["by_message"]
        comm[c] = {"n_inputs": logs[c, LR_GRID[0], 1]["n_inputs"], "n_parameters": fa["n_parameters"], "rounds": R,
                   "fedavg": {"setup_scaling": bf["up:scaling statistics"] + bf["down:scaling statistics"], "setup_reference": 0,
                              "per_round_up": bf["up:local model weights"] / R, "per_round_down": bf["down:global model weights"] / R, "final_broadcast": bf["down:final global model weights"]},
                   "dcfed": {"setup_scaling": bd["up:scaling statistics"] + bd["down:scaling statistics"], "setup_reference": bd["down:reference set features"],
                             "per_round_up": bd["up:predictions, uncertainties, performance, size"] / R, "per_round_down": bd["down:retained indices and pseudo-labels"] / R, "final_broadcast": 0}}
        for m in ("fedavg", "dcfed"):
            k = comm[c][m]; k["setup"] = k["setup_scaling"] + k["setup_reference"]; k["per_round"] = k["per_round_up"] + k["per_round_down"]
            k["at_50_rounds"] = k["setup"] + R * k["per_round"] + k["final_broadcast"]
            assert k["at_50_rounds"] == logs[c, LR_GRID[0], 1][m]["comms"]["total_bytes"]
            k["to_selected_round_by_seed"] = {s: k["setup"] + sel[c, m]["step"][s] * k["per_round"] + k["final_broadcast"] for s in SEEDS}
            k["to_selected_round_mean"] = float(np.mean(list(k["to_selected_round_by_seed"].values())))
            k["selected_round_mean"] = float(np.mean(list(sel[c, m]["step"].values())))
    bytes_to = lambda c, m, r: comm[c][m]["setup"] + r * comm[c][m]["per_round"] + comm[c][m]["final_broadcast"]

    # ------------------------------------------------------------------ models to score: selected, fixed 50 rounds, matched budgets
    V = {}                                                                     # name -> list over seeds of (models x validation assessments)
    def take(c, m, s, lr, step):
        P = np.load(RUNS / f"{tag(c, lr, s)}.npz")[m][step][..., n_in:].astype(np.float64)
        return np.nan_to_num(P.reshape(-1, len(y_va)), nan=0.5)
    budgets = {}
    for c in CONFIGS:
        for m in METHODS: V[c, m, "selected"] = [take(c, m, s, sel[c, m]["lr"], sel[c, m]["step"][s]) for s in SEEDS]
        for m in ("fedavg", "dcfed"): V[c, m, "fixed50"] = [take(c, m, s, sel[c, m]["lr"], comm[c]["rounds"]) for s in SEEDS]
        V[c, "dcfed", "after_warm_up"] = [take(c, "dcfed", s, sel[c, "dcfed"]["lr"], 0) for s in SEEDS]
        B = {f"FedAvg {r} round" + ("s" if r > 1 else ""): bytes_to(c, "fedavg", r) for r in (1, 2, 5, 10, 50)}; B["DCFed 50 rounds"] = bytes_to(c, "dcfed", 50)
        budgets[c] = {}
        for name, b in B.items():
            row = {"bytes": b}
            for m in ("fedavg", "dcfed"):
                rmax = int(min(comm[c]["rounds"], np.floor((b - comm[c][m]["setup"] - comm[c][m]["final_broadcast"]) / comm[c][m]["per_round"] + 1e-9)))
                lr = sel[c, m]["lr"]
                steps = {s: (int(inner[c, m, lr, s][1:rmax + 1].argmax()) + 1 if rmax >= 1 else 0) for s in SEEDS}
                V[c, m, "budget " + name] = [take(c, m, s, lr, steps[s]) for s in SEEDS]
                row[m] = {"rounds_within_budget": max(rmax, 0), "round_used_by_seed": steps, "set_up_fits_in_budget": bool(b >= comm[c][m]["setup"]),
                          "note": "" if rmax >= 1 else ("initial model, no training" if m == "fedavg" else "client models after the initial local training, no exchange round")}
            budgets[c][name] = row

    # ------------------------------------------------------------------ participant bootstrap, the same draws for everything
    rng = np.random.default_rng(S.split_seed); ids = np.unique(pid_va); rows = [np.flatnonzero(pid_va == i) for i in ids]
    draws = [np.concatenate([rows[j] for j in rng.integers(0, len(ids), len(ids))]) for _ in range(N_BOOT)]
    def seed_metrics(Ps, idx=None):
        """(seeds x 2): AUROC and AUPRC of each seed = mean over its models."""
        yy = y_va if idx is None else y_va[idx]; out = np.zeros((len(Ps), 2))
        for i, P in enumerate(Ps):
            Q = P if idx is None else P[:, idx]
            out[i, 0] = aurocs(yy, Q).mean(); out[i, 1] = np.mean([auprc(yy, q) for q in Q])
        return out
    point = {k: seed_metrics(v) for k, v in V.items()}
    boot = {k: np.zeros((N_BOOT, len(SEEDS), 2), np.float32) for k in V}
    for b, idx in enumerate(draws):
        for k, v in V.items(): boot[k][b] = seed_metrics(v, idx)
        if b % 200 == 0: print("bootstrap", b, flush=True)
    def summ(k):
        p, bt = point[k], boot[k]
        return {met: {**est(p[:, j].mean(), bt[:, :, j].mean(1)), "by_seed": [est(p[i, j], bt[:, i, j]) for i in range(len(SEEDS))],
                      "range_over_seeds": [float(p[:, j].min()), float(p[:, j].max())]} for j, met in enumerate(("auroc", "auprc"))}
    def diff(k1, k2):
        d, bd = point[k1] - point[k2], boot[k1] - boot[k2]
        return {met: {**est(d[:, j].mean(), bd[:, :, j].mean(1)), "by_seed": [est(d[i, j], bd[:, i, j]) for i in range(len(SEEDS))],
                      "seeds_positive": int((d[:, j] > 0).sum()), "range_over_seeds": [float(d[:, j].min()), float(d[:, j].max())]} for j, met in enumerate(("auroc", "auprc"))}

    R = {"model": "hand-written MLP 32-16 (matched comparison)" if MLP else "native AutoGluon NN_TORCH", "cohort": "validation participants of the main study (reused cohort; not an external validation)",
         "n_validation": {"participants": int(len(ids)), "assessments": int(len(y_va)), "positive": int(y_va.sum()), "prevalence": float(y_va.mean())},
         "n_inner": {"assessments": int(n_in), "positive": int(y_in.sum())}, "n_boot": N_BOOT, "seeds": SEEDS, "lr_grid": LR_GRID,
         "combination_over_seeds": "metric per seed (DCFed and local: mean over the 5 client models), then mean over the 5 seeds; the same inside every bootstrap draw of whole validation participants",
         "selection": {c: {m: {"lr": sel[c, m]["lr"], "step_by_seed": sel[c, m]["step"], "inner_auroc_by_lr": sel[c, m]["inner_auroc_by_lr"],
                               "unit": "round" if m in ("fedavg", "dcfed") else ("epochs = 2 x (step + 1)" if m == "pooled" else "epochs = 4 x (step + 1)")} for m in METHODS} for c in CONFIGS},
         "failed_jobs": failed, "communication": comm, "performance": {}, "fedavg_minus_dcfed": {}, "added_input": [], "budgets": {}, "pseudo_labels": {}}
    for c in CONFIGS:
        R["performance"][c] = {m: {v: summ((c, m, v)) for v in ("selected", "fixed50", "after_warm_up") if (c, m, v) in V} for m in METHODS}
        R["fedavg_minus_dcfed"][c] = {v: diff((c, "fedavg", v), (c, "dcfed", v)) for v in ("selected", "fixed50")}
        R["fedavg_minus_dcfed"][c]["fedavg_minus_pooled"] = diff((c, "fedavg", "selected"), (c, "pooled", "selected"))
        R["fedavg_minus_dcfed"][c]["dcfed_minus_local"] = diff((c, "dcfed", "selected"), (c, "local", "selected"))
        R["fedavg_minus_dcfed"][c]["dcfed_selected_minus_after_warm_up"] = diff((c, "dcfed", "selected"), (c, "dcfed", "after_warm_up"))
        R["budgets"][c] = {name: {**row, "fedavg_auroc": summ((c, "fedavg", "budget " + name))["auroc"], "dcfed_auroc": summ((c, "dcfed", "budget " + name))["auroc"],
                                  "fedavg_minus_dcfed_auroc": diff((c, "fedavg", "budget " + name), (c, "dcfed", "budget " + name))["auroc"]} for name, row in budgets[c].items()}
        lr = sel[c, "dcfed"]["lr"]; A = [logs[c, lr, s]["dcfed"]["audits"] for s in SEEDS]; n_ref = logs[c, lr, 1]["dcfed"]["n_reference"]; pos = logs[c, lr, 1]["dcfed"]["reference_positive_hidden"]
        g = lambda key: np.array([[a[key] for a in seed] for seed in A], float)                      # seeds x rounds
        ret, pp, tp, ag, hit = g("n_retained"), g("pseudo_positive"), g("true_positive_retained"), g("agree"), g("true_positive_labelled_positive")
        R["pseudo_labels"][c] = {"lr": lr, "n_reference": n_ref, "reference_prevalence_hidden": pos / n_ref, "retained_per_round": float(ret.mean()),
                                 "share_positive_pseudo_labels": float(pp.sum() / ret.sum()), "share_truly_positive_among_retained": float(tp.sum() / ret.sum()),
                                 "agreement_with_hidden_labels": float(ag.sum() / ret.sum()), "sensitivity": float(hit.sum() / max(tp.sum(), 1)),
                                 "by_round": {"share_positive_pseudo_labels": (pp.sum(0) / ret.sum(0)).tolist(), "share_truly_positive": (tp.sum(0) / ret.sum(0)).tolist(),
                                              "agreement": (ag.sum(0) / ret.sum(0)).tolist(), "sensitivity": (hit.sum(0) / np.maximum(tp.sum(0), 1)).tolist()},
                                 "warm_up_epochs_kept_mean": float(np.mean([logs[c, lr, s]["dcfed"]["warm_up_epochs_kept"] for s in SEEDS]))}
    for what, a, b in ADDED:
        R["added_input"].append({"input_added": what, "comparison": f"{a} against {b}", **{m: diff((a, m, "selected"), (b, m, "selected")) for m in ("fedavg", "dcfed")}})
    # by-round curves on the validation participants at the selected learning rate (descriptive; not used for any choice)
    R["curves"] = {}
    for c in CONFIGS:
        cur = {}
        for m in ("fedavg", "dcfed"):
            lr = sel[c, m]["lr"]; acc = []
            for s in SEEDS:
                P = np.load(RUNS / f"{tag(c, lr, s)}.npz")[m][..., n_in:].astype(np.float64); P = np.nan_to_num(P, nan=0.5)
                a = aurocs(y_va, P.reshape(-1, len(y_va))).reshape(P.shape[:-1]); acc.append(a if a.ndim == 1 else a.mean(1))
            cur[m] = {"validation_auroc_by_round": np.mean(acc, 0).tolist(), "inner_auroc_by_round": np.mean([inner[c, m, lr, s] for s in SEEDS], 0).tolist(),
                      "bytes_by_round": [comm[c][m]["setup"] + r * comm[c][m]["per_round"] + (comm[c][m]["final_broadcast"] if r else 0) for r in range(comm[c]["rounds"] + 1)]}
        R["curves"][c] = cur

    # ------------------------------------------------------------------ verification over all jobs
    L = list(logs.values()); fa = [l["fedavg"] for l in L]; dc = [l["dcfed"] for l in L]
    R["verification"] = {"jobs": len(L), "autogluon_versions": sorted({l["autogluon"] for l in L}) if not MLP else None,
                         "model_classes": sorted({l["model"]["class"] for l in L}), "network_classes": sorted({l["model"]["network"] for l in L}),
                         "inputs_all_continuous_single_column": bool(all(l["model"]["types"]["continuous"] == l["n_inputs"] and sum(l["model"]["types"].values()) == l["n_inputs"] for l in L)),
                         "input_order_hashes_by_config": {c: sorted({logs[c, lr, s]["model"]["input_order_sha"] for lr in LR_GRID for s in SEEDS}) for c in CONFIGS},
                         "clients_identical_on_reference_inputs": bool(all(x["preprocessing"]["clients_identical_on_reference_inputs"] for x in fa + dc)),
                         "max_gap_to_independent_scaling": float(max(x["preprocessing"]["max_abs_gap_to_independent_scaling"] for x in fa + dc)),
                         "fedavg": {k: bool(all(x["checks"][k] for x in fa)) for k in ("loaded_equals_sent", "trained_from_loaded", "returned_differs", "bytes_as_expected", "weight_shapes_identical")},
                         "fedavg_max_gap_server_mean": float(max(x["checks"]["max_gap_server_mean"] for x in fa)), "fedavg_weight_messages_per_job": sorted({x["weight_messages"] for x in fa}),
                         "fedavg_jobs_where_some_round_returned_identical_weights": int(sum(not x["checks"]["returned_differs"] for x in fa)),
                         "dcfed": {k: bool(all(x["checks"][k] for x in dc)) for k in dc[0]["checks"]}, "dcfed_weight_messages": int(sum(x["weight_messages"] for x in dc)),
                         "dcfed_message_types": sorted({t for x in dc for t in x["message_types"]}), "dcfed_jobs_with_invalid_reference_predictions": int(sum(not x["checks"]["reference_predictions_valid"] for x in dc)),
                         "failed_method_runs": len(failed), "seconds_mean": {"fedavg": float(np.mean([x["seconds"] for x in fa])), "dcfed": float(np.mean([x["seconds"] for x in dc]))}}
    RES.write_text(json.dumps(R, indent=1))
    if not MLP: report(R)
    print(json.dumps(R["verification"], indent=1))


def f3(x): return f"{x:.3f}"
def e3(d): return f"{d['estimate']:.3f} ({d['ci'][0]:.3f} to {d['ci'][1]:.3f})"
def s3(d): return f"{d['estimate']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})"
def mb(b): return f"{b / 1e6:.2f}"


def report(R):
    T = OUT / "tables"; T.mkdir(exist_ok=True); md = []
    def table(name, title, head, rows):
        with open(T / f"{name}.csv", "w", newline="") as f: csv.writer(f).writerows([head] + rows)
        md.extend(["", f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])
    v = R["n_validation"]
    md += ["# FedAvg and DCFed with native AutoGluon NN_TORCH as the local model: all seven input configurations", "",
           f"Outcome: PHQ-9 of 10 or more 3 months ahead. Evaluation: {v['assessments']} assessments of {v['participants']} validation participants ({v['positive']} positive). "
           "This is the validation cohort of the main study, which was used for selection there and scored in earlier follow-ups: a reused cohort, and five seeds are not an independent or external validation. "
           "The test participants were not read. Learning rate and round were chosen on held-out training participants (inner participants) only.", "",
           "Combination over seeds: " + R["combination_over_seeds"] + f". 95% CIs: {R['n_boot']} draws of whole participants, same draws for all rows."]
    P, Dd, C, Sel = R["performance"], R["fedavg_minus_dcfed"], R["communication"], R["selection"]
    table("performance_selected", "Selected models (learning rate and round chosen on the inner participants)",
          ["Input", "FedAvg AUROC (95% CI)", "DCFed AUROC (95% CI)", "FedAvg minus DCFed, AUROC", "FedAvg higher in seeds", "FedAvg AUPRC", "DCFed AUPRC", "FedAvg minus DCFed, AUPRC"],
          [[c, e3(P[c]["fedavg"]["selected"]["auroc"]), e3(P[c]["dcfed"]["selected"]["auroc"]), s3(Dd[c]["selected"]["auroc"]), f"{Dd[c]['selected']['auroc']['seeds_positive']} of 5",
            e3(P[c]["fedavg"]["selected"]["auprc"]), e3(P[c]["dcfed"]["selected"]["auprc"]), s3(Dd[c]["selected"]["auprc"])] for c in P])
    table("performance_fixed50", "Fixed 50 rounds (selected learning rate, no choice of round)",
          ["Input", "FedAvg AUROC (95% CI)", "DCFed AUROC (95% CI)", "FedAvg minus DCFed, AUROC", "FedAvg AUPRC", "DCFed AUPRC", "FedAvg minus DCFed, AUPRC"],
          [[c, e3(P[c]["fedavg"]["fixed50"]["auroc"]), e3(P[c]["dcfed"]["fixed50"]["auroc"]), s3(Dd[c]["fixed50"]["auroc"]),
            e3(P[c]["fedavg"]["fixed50"]["auprc"]), e3(P[c]["dcfed"]["fixed50"]["auprc"]), s3(Dd[c]["fixed50"]["auprc"])] for c in P])
    table("benchmarks", "Benchmarks with the same network: pooled training, local training, DCFed clients after their initial local training",
          ["Input", "Pooled AUROC", "Local AUROC", "DCFed after initial local training", "FedAvg minus pooled", "DCFed minus local", "DCFed selected minus after initial training"],
          [[c, e3(P[c]["pooled"]["selected"]["auroc"]), e3(P[c]["local"]["selected"]["auroc"]), e3(P[c]["dcfed"]["after_warm_up"]["auroc"]), s3(Dd[c]["fedavg_minus_pooled"]["auroc"]),
            s3(Dd[c]["dcfed_minus_local"]["auroc"]), s3(Dd[c]["dcfed_selected_minus_after_warm_up"]["auroc"])] for c in P])
    table("per_seed", "AUROC by seed, selected models", ["Input", "Method"] + [f"Seed {s}" for s in R["seeds"]] + ["Range"],
          [[c, m] + [f3(x["estimate"]) for x in P[c][m]["selected"]["auroc"]["by_seed"]] + ["{:.3f} to {:.3f}".format(*P[c][m]["selected"]["auroc"]["range_over_seeds"])] for c in P for m in ("fedavg", "dcfed")])
    table("selection", "Selection on the inner participants", ["Input", "Method", "Learning rate", "Round (or step) by seed", "Inner AUROC by learning rate"],
          [[c, m, Sel[c][m]["lr"], ", ".join(str(x) for x in Sel[c][m]["step_by_seed"].values()), ", ".join(f"{k}: {x:.3f}" for k, x in Sel[c][m]["inner_auroc_by_lr"].items())] for c in Sel for m in Sel[c]])
    table("added_input", "Change in AUROC when an input category is added (selected models)", ["Input added", "Comparison", "FedAvg (95% CI)", "DCFed (95% CI)"],
          [[a["input_added"], a["comparison"], s3(a["fedavg"]["auroc"]), s3(a["dcfed"]["auroc"])] for a in R["added_input"]])
    table("communication", "Payload bytes, all 5 clients, both directions (identical for every seed and learning rate)",
          ["Input", "Inputs", "Weights", "Method", "Set-up: scaling", "Set-up: reference inputs", "Per round, up", "Per round, down", "Final broadcast", "50 rounds, MB", "Selected round (mean)", "To selected round, MB"],
          [[c, C[c]["n_inputs"], C[c]["n_parameters"], m, k["setup_scaling"], k["setup_reference"], int(k["per_round_up"]), int(k["per_round_down"]), k["final_broadcast"], mb(k["at_50_rounds"]),
            f"{k['selected_round_mean']:.1f}", mb(k["to_selected_round_mean"])] for c in C for m, k in (("fedavg", C[c]["fedavg"]), ("dcfed", C[c]["dcfed"]))])
    table("budgets", "Matched byte budgets (each method: the round chosen on the inner participants among the rounds it completes within the budget)",
          ["Input", "Budget", "MB", "FedAvg rounds possible", "DCFed rounds possible", "FedAvg AUROC", "DCFed AUROC", "FedAvg minus DCFed (95% CI)", "Note"],
          [[c, name, mb(b["bytes"]), b["fedavg"]["rounds_within_budget"], b["dcfed"]["rounds_within_budget"], f3(b["fedavg_auroc"]["estimate"]), f3(b["dcfed_auroc"]["estimate"]), s3(b["fedavg_minus_dcfed_auroc"]),
            "; ".join(x for x in (("FedAvg: " + b["fedavg"]["note"]) if b["fedavg"]["note"] else "", ("DCFed: " + b["dcfed"]["note"] + ("" if b["dcfed"]["set_up_fits_in_budget"] else "; its set-up alone exceeds the budget")) if b["dcfed"]["note"] else "") if x)]
           for c in R["budgets"] for name, b in R["budgets"][c].items()])
    pl = R["pseudo_labels"]
    table("pseudo_labels", "Pseudo-labels of DCFed at the selected learning rate, all 50 rounds and 5 seeds",
          ["Input", "Retained per round", "Positive pseudo-labels, %", "Truly positive among retained, %", "Agreement with hidden labels, %", "Sensitivity, %", "Epochs kept from the initial training (mean)"],
          [[c, f"{x['retained_per_round']:.0f}", f"{100 * x['share_positive_pseudo_labels']:.1f}", f"{100 * x['share_truly_positive_among_retained']:.1f}", f"{100 * x['agreement_with_hidden_labels']:.1f}",
            f"{100 * x['sensitivity']:.1f}", f"{x['warm_up_epochs_kept_mean']:.1f}"] for c, x in pl.items()])
    md += ["", "## Verification over all jobs", "", "```", json.dumps(R["verification"], indent=1), "```", "", f"Failed method runs (non-finite or constant predictions at some step): {len(R['failed_jobs'])}."]
    if R["failed_jobs"]: md += ["", "```", json.dumps(R["failed_jobs"]), "```"]
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
