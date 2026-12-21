"""HRV and PHQ-9 data set, illustration of the RQ1 and RQ2 pattern in 49 people (results/hrv_phq9_rq12/PROTOCOL.md).
  ../../.venv-autogluon/bin/python hp_rq12.py [--workers N]     refuses to run twice
"""
import copy, json, shutil, sys, tempfile, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts" / "psyche_fl"))
from metrics import auprc
from ag_fed_native import initial_weights
from agp_native import SchemaClient
from server import Server

RAW = ROOT / "research_datasets" / "old" / "hrv_sleep_diaries"; OUT = ROOT / "results" / "hrv_phq9_rq12"
CONFIGS = {"W": "W", "C": "C", "Q": "Q", "W+C": "WC", "W+Q": "WQ", "C+Q": "CQ", "W+C+Q": "WCQ"}; ADD = [("W+C", "C"), ("W+Q", "Q"), ("W+C+Q", "C+Q")]
REPEATS, FOLDS, NC, LR, ROUNDS, EPOCHS, CUT, N_BOOT, BOOT_SEED = 10, 5, 5, 0.001, 50, 2, 5, 2000, 20261217; LR_C = [10.0 ** k for k in np.arange(-4, 2.01, 0.5)]
SIG = ["HR", "sdnn", "rmssd", "pnn50", "lf", "hf", "lf/hf", "steps"]; CCOLS = ["sex", "age", "marriage", "occupation", "smartwatch", "regular", "exercise", "coffee", "smoking", "drinking", "height", "weight"]
RULE = Server.__new__(Server); torch.set_num_threads(1)


def load():
    s = pd.read_csv(RAW / "survey.csv").sort_values("deviceId").reset_index(drop=True); h = pd.read_csv(RAW / "sensor_hrv_filtered.csv", usecols=["deviceId", "ts_start"] + SIG)
    h = h[(h.ts_start - h.groupby("deviceId").ts_start.transform("median")).abs() <= 60 * 86400e3]; h = h[h.ts_start - h.groupby("deviceId").ts_start.transform("min") < 14 * 86400e3]
    g = h.groupby("deviceId"); W = pd.concat([g.size().rename("windows"), g[SIG].mean().add_suffix(", mean"), g[SIG].std(ddof=1).add_suffix(", SD")], axis=1).reindex(s.deviceId)
    Q = np.c_[s.PHQ9_2, (s.PHQ9_2 >= CUT).astype(float), s.PHQ9_1].astype(float); y = (s.PHQ9_F >= CUT).to_numpy().astype(np.int64)
    return {"W": W.to_numpy(float), "C": s[CCOLS].to_numpy(float), "Q": Q}, y, {"W": list(W.columns), "C": CCOLS, "Q": ["PHQ-9 in the middle", "PHQ-9 of 5 or higher in the middle", "PHQ-9 at the start"]}


def aurocs(y, P):
    n1 = y.sum(); n0 = len(y) - n1; return (rankdata(P, axis=1)[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def fedavg(Xtr, ytr, Xte, names, seed, work):
    """FedAvg loop of scripts/psyche_fl/agp_run.py::job (same client class, same aggregation rule), fixed learning rate and rounds."""
    groups = np.array_split(np.random.default_rng(seed).permutation(len(ytr)), NC)
    cl = [SchemaClient(i, Xtr[g], ytr[g], Xtr[g], ytr[g], names, str(Path(work) / f"client{i + 1}"), seed) for i, g in enumerate(groups)]
    mean, sd = RULE.combine_statistics([c.statistics() for c in cl])
    for c in cl: c.build(mean, sd, LR)
    probe = pd.DataFrame(np.random.default_rng(0).normal(size=(16, len(names))), columns=names); desc = cl[0].describe(probe); gw = initial_weights(desc["architecture"], seed); holder = copy.deepcopy(cl[0].model)
    for r in range(1, ROUNDS + 1):
        rec, sizes = [], []
        for c in cl:
            c.set_weights(gw); c.new_optimizer(); c.train(EPOCHS, r); rec.append(c.get_weights()); sizes.append(len(c.y))
        p = np.asarray(sizes, np.float64); p /= p.sum(); gw = [sum(pi * w[k].astype(np.float64) for pi, w in zip(p, rec)).astype(np.float32) for k in range(len(gw))]
    holder.model.load_state_dict({k: torch.from_numpy(a) for k, a in zip(holder.model.state_dict(), gw)})
    return np.asarray(holder.predict_proba(pd.DataFrame(Xte, columns=names)), np.float64)


def repeat(rep):
    B, y, _ = load(); out = {(c, m): np.full(len(y), np.nan) for c in CONFIGS for m in ("fedavg", "logistic")}; work = tempfile.mkdtemp(prefix="hp_rq12_")
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=rep).split(y, y):
        for c, blocks in CONFIGS.items():
            X = np.hstack([B[b] for b in blocks]); names = [f"{b.lower()}{j:03d}" for b in blocks for j in range(B[b].shape[1])]
            mean = np.nan_to_num(np.nanmean(X[tr], 0)); sd = np.nan_to_num(np.nanstd(X[tr], 0)) + 1e-9; Z = np.nan_to_num((X - mean) / sd)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); m = LogisticRegressionCV(Cs=LR_C, cv=StratifiedKFold(5, shuffle=True, random_state=rep), scoring="roc_auc", penalty="l2", solver="lbfgs", max_iter=5000).fit(Z[tr], y[tr])
            out[c, "logistic"][te] = m.predict_proba(Z[te])[:, 1]; out[c, "fedavg"][te] = fedavg(X[tr], y[tr], X[te], names, rep, work)
    shutil.rmtree(work, ignore_errors=True); return rep, {f"{c}|{m}": v for (c, m), v in out.items()}


if __name__ == "__main__":
    assert not (OUT / "results.json").exists(), "results exist; this analysis is run once"; assert (OUT / "PROTOCOL.md").exists()
    B, y, names = load(); n = len(y); assert n == 49 and not np.isnan(B["Q"]).any()
    with ProcessPoolExecutor(max_workers=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 5) as ex: res = dict(ex.map(repeat, range(1, REPEATS + 1)))
    P = {k: np.array([res[r][k] for r in range(1, REPEATS + 1)]) for k in res[1]}; P["Q|raw"] = B["Q"][:, 0][None]; assert all(np.isfinite(v).all() for v in P.values())
    def met(k, idx=None):
        yy = y if idx is None else y[idx]; Q = P[k] if idx is None else P[k][:, idx]; return np.array([aurocs(yy, Q).mean(), np.mean([auprc(yy, q) for q in Q])])
    rng = np.random.default_rng(BOOT_SEED); draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]; draws = [d for d in draws if 0 < y[d].sum() < n]
    point = {k: met(k) for k in P}; boot = {k: np.array([met(k, d) for d in draws]) for k in P}; ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    S = lambda k: {mt: {"estimate": float(point[k][j]), "ci95": ci(boot[k][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    Dd = lambda a, b: {mt: {"estimate": float(point[a][j] - point[b][j]), "ci95": ci(boot[a][:, j] - boot[b][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    R = {"analysis": "HRV and PHQ-9 data set, illustration in 49 people; repeated cross-validation; all participants used in earlier analyses", "outcome": "PHQ-9 of 5 or higher at the end of 4 weeks",
         "participants": int(n), "events": int(y.sum()), "event_rate": float(y.mean()), "repeats": REPEATS, "folds": FOLDS, "fedavg": {"clients": NC, "learning_rate": LR, "rounds": ROUNDS, "epochs_per_round": EPOCHS, "selection": "none (fixed)"},
         "n_inputs": {b: len(v) for b, v in names.items()}, "inputs": names, "missing_share": {b: float(np.isnan(B[b]).mean()) for b in B}, "n_boot": len(draws),
         "performance": {c: {m: S(f"{c}|{m}") for m in ("fedavg", "logistic")} for c in CONFIGS}, "benchmark_phq9_middle": S("Q|raw"),
         "auroc_range_over_repeats": {c: {m: [float(aurocs(y, P[f"{c}|{m}"]).min()), float(aurocs(y, P[f"{c}|{m}"]).max())] for m in ("fedavg", "logistic")} for c in CONFIGS},
         "wearable_added": {f"{a} minus {b}": {m: Dd(f"{a}|{m}", f"{b}|{m}") for m in ("fedavg", "logistic")} for a, b in ADD}}
    (OUT / "results.json").write_text(json.dumps(R, indent=1)); f = lambda d: f"{d['estimate']:.3f} ({d['ci95'][0]:.3f} to {d['ci95'][1]:.3f})"
    print(n, "participants,", int(y.sum()), "events")
    for c in CONFIGS: print(f"{c:6s} FedAvg {f(R['performance'][c]['fedavg']['auroc'])} | logistic {f(R['performance'][c]['logistic']['auroc'])} | repeats FedAvg {R['auroc_range_over_repeats'][c]['fedavg']}")
    print("raw PHQ-9 middle", f(R["benchmark_phq9_middle"]["auroc"]))
    for k, d in R["wearable_added"].items(): print(k, "FedAvg", f(d["fedavg"]["auroc"]), "| logistic", f(d["logistic"]["auroc"]))
