"""Baseline verification and calibration for the per-person study, from SAVED predictions (nothing is retrained in
federated form; the 100-round grid is not rerun; the test participants are not in the data file).

Reads   research_datasets/psyche_fl/per_person_newly/runs/*.npz   (80 jobs, run of 2026-12-14) and data.npz
        results/psyche_fl/per_person_newly/results.json            (to assert that the selections reproduce)
Refits  only the two pooled benchmarks (logistic regression, LightGBM), exactly as ppn_eval.baselines does: fitted on
        the fitting visits, setting chosen on the internal holdout. Their predictions were not saved by the first run;
        the AUROCs are asserted to equal the saved ones.
Writes  results/psyche_fl/per_person_newly/manuscript_support/{calibration.json, CALIBRATION_TABLES.md,
        BASELINES_MATCHED.md, calibration_matched.png, calibration_all.png}
Calibration: Brier score; calibration intercept (logistic model with the logit of the prediction as offset, i.e.
calibration-in-the-large); calibration slope (logistic regression of the outcome on the logit). Each is computed per
seed and averaged; 95% percentile intervals from 2000 resamples of whole participants (seed 20261215).
Recalibration (reported separately): intercept and slope fitted on the internal-holdout visits of the same kind, per
seed, frozen, then applied to the validation visits.
Usage (from scripts/psyche_fl):  python ppn_support.py
"""
from __future__ import annotations
import json
import numpy as np
import ppn_common as C, ppn_eval as E

OUT = C.OUT / "manuscript_support"; N_BOOT, SEED = 2000, 20261215
RUN = "run of 2026-12-14 (results/psyche_fl/per_person_newly/run_logs.json; job ids <inputs>_lr<rate>_s<seed>)"
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
expit = lambda z: 1 / (1 + np.exp(-z))


def fit(z, y, slope=True):
    """Logistic regression y ~ a + b z (slope=True) or y ~ a + offset(z) (slope=False). Newton steps; returns (a, b)."""
    if y.min() == y.max() or (slope and np.ptp(z) < 1e-9): return (np.nan, np.nan)
    a, b = 0.0, 1.0
    for _ in range(50):
        p = expit(np.clip(a + b * z, -30, 30)); w = np.clip(p * (1 - p), 1e-10, None); r = y - p
        if slope:
            H = np.array([[w.sum(), (w * z).sum()], [(w * z).sum(), (w * z * z).sum()]]); g = np.array([r.sum(), (r * z).sum()])
            try: d = np.linalg.solve(H + 1e-10 * np.eye(2), g)
            except np.linalg.LinAlgError: return (np.nan, np.nan)
            a, b = a + d[0], b + d[1]
        else:
            d = r.sum() / w.sum(); a += d; d = [d]
        if np.abs(d).max() < 1e-9: break
    return (a, b) if abs(a) < 50 and abs(b) < 50 else (np.nan, np.nan)


def cal(y, preds):
    """Mean over seeds of Brier, intercept (offset model), slope, mean prediction."""
    o = []
    for p in preds:
        z = logit(p); o.append([np.mean((np.clip(p, 0, 1) - y) ** 2), fit(z, y, False)[0], fit(z, y, True)[1], p.mean()])
    return np.nanmean(np.array(o, float), 0) if len(o) else np.full(4, np.nan)


def main(D=None, sel=None, saved=None, check=True):
    """Defaults: the development evaluation. ppn_final.py passes its own data, frozen selection and results (check=False)."""
    import warnings; warnings.simplefilter("ignore")
    D = D or C.load(); sel = sel or E.select(E.load_runs(C.PRIV / "runs", D), D); saved = saved or json.loads((C.OUT / "results.json").read_text())
    for i in (sel if check else ()):                                                  # the selections of the first evaluation reproduce
        for r in E.SELECTED: assert sel[i][r]["lr"] == saved["selection"][i][r]["lr"] and list(map(int, sel[i][r].get("round_by_seed", []))) == saved["selection"][i][r].get("round_by_seed", [])
    rows = sel["W"]["rows"]; has = sel["W"]["has_support"]; val = D["part"][rows] == C.VAL; hold = D["part"][rows] == C.INNER; y = D["y"][rows]; pid = D["pidx"][rows]
    base = E.baselines(D, rows); OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    R = {"status": saved["status"], "source": RUN, "sets": {}, "note_phq9": "The PHQ-9 score at T is a ranking, not a probability; no calibration measure is computed for it.",
         "sparse_events_note": "Visits with earlier labels hold few events; calibration slopes and curves from so few events are unstable and are shown for description only."}
    names = {"matched": ("Evaluation visits with earlier labels (matched)", val & has, hold & has), "all": ("All eligible evaluation visits", val, hold)}
    curves = {}
    for key, (title, m, hm) in names.items():
        models = {}
        for i in ("W", "W+Q"):
            for r in E.REGIMES:
                if r == "local" and key != "matched": continue
                k = "fedavg_matched" if (r == "fedavg" and key == "matched") else r
                lab = {"fedavg": "Shared FedAvg", "personalized": "Per-person fine-tuning" if key == "matched" else "Per-person fine-tuning; shared model where no earlier label", "local": "Local only"}[r]
                models[f"{lab} | {i}"] = sel[i][k]["pred"]
            for b in ("Logistic regression, pooled", "LightGBM, pooled"): models[f"{b} | {i}"] = base[f"{b} | {i}"]["pred"]
        # the refitted benchmarks equal the saved evaluation
        sm = saved["sets"][key]["models"]
        for b in (("Logistic regression, pooled", "LightGBM, pooled") if check else ()):
            for i in ("W", "W+Q"): assert abs(E.auroc(y[m], models[f"{b} | {i}"][0][m]) - sm[f"{b} | {i}"]["auroc"]) < 1e-9, (b, i)
        ys = y[m]; u, inv = np.unique(pid[m], return_inverse=True); grp = [np.flatnonzero(inv == j) for j in range(len(u))]
        draws = [np.concatenate([grp[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(N_BOOT)]
        S = {"title": title, "visits": int(m.sum()), "participants": int(len(u)), "events": int(ys.sum()), "holdout_visits_for_recalibration": int(hm.sum()), "holdout_events": int(y[hm].sum()), "models": {}}
        for name, preds in models.items():
            pv = [p[m] for p in preds]; ab = [fit(logit(p[hm]), y[hm]) for p in preds]                                  # recalibration constants: internal holdout only
            rc = [expit(a + b * logit(p)) if np.isfinite(a) else p for p, (a, b) in zip(pv, ab)]
            out = {}
            for tag, P in (("original", pv), ("recalibrated_on_internal_holdout", rc)):
                pt = cal(ys, P); bd = np.array([cal(ys[ix], [p[ix] for p in P]) for ix in draws]); q = lambda j: [float(x) for x in np.nanpercentile(bd[:, j], [2.5, 97.5])]
                out[tag] = {"brier": float(pt[0]), "brier_ci95": q(0), "intercept": float(pt[1]), "intercept_ci95": q(1), "slope": float(pt[2]), "slope_ci95": q(2), "mean_prediction": float(pt[3]),
                            "observed_rate": float(ys.mean()), "resamples_without_a_slope": int(np.isnan(bd[:, 2]).sum())}
            out["recalibration_constants_by_seed"] = [[float(a), float(b)] for a, b in ab]; out["seeds"] = len(preds); S["models"][name] = out
            if name.endswith("| W"):
                nb = 5 if key == "matched" else 10; pts = []
                for p in pv:
                    o = np.argsort(p, kind="stable"); pts.append([[p[c].mean(), ys[c].mean()] for c in np.array_split(o, nb)])
                curves[key, name] = np.mean(pts, 0)
        S["reference_brier_of_the_observed_rate"] = float(ys.mean() * (1 - ys.mean())); R["sets"][key] = S
    R["recalibration_rule"] = "intercept and slope fitted per seed on the internal-holdout visits of the same kind; constants in recalibration_constants_by_seed"
    (OUT / "calibration.json").write_text(json.dumps(R, indent=1)); plots(curves, R); (OUT / "CALIBRATION_TABLES.md").write_text(cal_table(R)); (OUT / "BASELINES_MATCHED.md").write_text(base_table(saved, base)); print(cal_table(R)); return R


def plots(curves, R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 9})
    for key in ("matched", "all"):
        items = [(n, c) for (k, n), c in curves.items() if k == key]; fig, axes = plt.subplots(1, len(items), figsize=(2.6 * len(items), 2.9), sharey=True); S = R["sets"][key]
        for ax, (n, c) in zip(axes, items):
            hi = 0.45; ax.plot([0, hi], [0, hi], color="black", lw=0.6, ls=":"); ax.plot(c[:, 0], c[:, 1], color="black", lw=1, marker="o", ms=3.5, mfc="white")
            ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_title(n.split(" | ")[0].replace("; shared model where no earlier label", "\n(shared model where no earlier label)"), fontsize=8); ax.set_xlabel("Mean predicted probability")
            for s in ("top", "right"): ax.spines[s].set_visible(False)
        axes[0].set_ylabel("Observed proportion"); fig.suptitle(f"{S['title']}: {S['visits']} visits, {S['events']} events; wearable inputs; {'5' if key == 'matched' else '10'} groups of equal size, mean of seeds", fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / f"calibration_{key}.png", dpi=300); plt.close(fig)


def cal_table(R) -> str:
    f = lambda d, k, n=3: ("not estimable" if not np.isfinite(d[k]) else f"{d[k]:.{n}f} ({d[k + '_ci95'][0]:.{n}f} to {d[k + '_ci95'][1]:.{n}f})")
    o = [f"# Calibration tables, per-person study ({R['status']})", "", f"Source of every number: saved predictions of the {R['source']}; file `calibration.json` in this folder, written by `scripts/psyche_fl/ppn_support.py`.",
         "Federated values are means of 5 seeds; pooled benchmarks have one fit. Intervals: 2000 resamples of whole participants. Intercept: 0 is ideal (negative = predictions too high on average). Slope: 1 is ideal (below 1 = predictions too extreme).",
         R["note_phq9"], R["sparse_events_note"], ""]
    for key, S in R["sets"].items():
        for tag, head in (("original", "original predictions"), ("recalibrated_on_internal_holdout", f"after recalibration fitted on the internal holdout only ({S['holdout_visits_for_recalibration']} visits, {S['holdout_events']} events) and frozen; SEPARATE from the original predictions")):
            o += [f"## {S['title']}: {head}", "", f"{S['visits']} visits, {S['participants']} participants, {S['events']} events (observed rate {S['events'] / S['visits']:.3f}). Brier score of always predicting the observed rate: {S['reference_brier_of_the_observed_rate']:.4f}.", "",
                  "| Model | Inputs | Mean prediction | Brier score (95% CI) | Calibration intercept (95% CI) | Calibration slope (95% CI) |", "|---|---|---|---|---|---|"]
            for n, d in S["models"].items(): a, b = n.split(" | "); x = d[tag]; o.append(f"| {a} | {b} | {x['mean_prediction']:.3f} | {f(x, 'brier', 4)} | {f(x, 'intercept', 2)} | {f(x, 'slope', 2)} |")
            o.append("")
    o += ["Plots: `calibration_matched.png` (5 groups) and `calibration_all.png` (10 groups), wearable inputs, original predictions.", ""]; return "\n".join(o)


def base_table(saved, base) -> str:
    o = ["# Matched baselines for the newly elevated outcome: verification", "", f"Status: {saved['status']}.",
         "Outcome: PHQ-9 < 10 at T and PHQ-9 >= 10 at the next scheduled assessment (T + 3 study months). Every row below was computed for this outcome on these visits by `scripts/psyche_fl/ppn_eval.py`;",
         "values are read from `results.json` of this evaluation (sets `matched` and `all`). No number is taken from the earlier elevated outcome or the five-group analysis.", "",
         "| Benchmark | Present | Inputs | Fitted on | Setting chosen on | Evaluation visits |", "|---|---|---|---|---|---|",
         "| Naive rule: current PHQ-9 >= 10 | yes (row 'Always negative') | none | nothing | nothing | same |",
         "| Current PHQ-9 score as a ranking (questionnaire benchmark) | yes | PHQ-9 at T; not a wearable input | nothing | cut on internal holdout | same |",
         "| Pooled logistic regression | yes | W, W+H, W+Q, W+H+Q (same columns and scaling as the networks) | 2506 eligible visits of 1243 fitting participants, pooled | inverse penalty from {0.001, 0.01, 0.1, 1} by internal-holdout AUROC | same |",
         "| Pooled LightGBM | yes | same four sets, unscaled | same fitting visits | trees {50, 200} x leaves {4, 15} by internal-holdout AUROC | same |",
         "| Shared FedAvg, per-person fine-tuning, local only | yes | same four sets | 1243 clients (one per fitting participant) | internal holdout | same; local only on matched visits only |", "",
         "The naive rule 'current PHQ-9 >= 10' predicts negative for every visit of this cohort, because the cohort is defined by a current score below 10. Its accuracy equals the share of visits without the event and it cannot rank visits (no AUROC).",
         "Selected settings of the pooled benchmarks: " + "; ".join(f"{k}: {v['setting']}" for k, v in base.items() if v["setting"]) + ".", ""]
    for key, title in (("matched", "A. Visits with earlier labels ({}): the three training approaches and the benchmarks on the same visits"),
                       ("all", "B. All eligible evaluation visits ({}): separate analysis; no local-only model exists here")):
        S = saved["sets"][key]; title = title.format(f"{S['visits']} visits, {S['participants']} participants, {S['positive']} events"); an = S["always_negative"]; o += [f"## {title}", "", "| Model | Inputs | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | Accuracy | Balanced accuracy |", "|---|---|---|---|---|---|---|---|",
                                                                 f"| Naive rule: current PHQ-9 >= 10 (always negative) | none | not defined | not defined | 0.000 | 1.000 | {an['accuracy']:.3f} | 0.500 |"]
        for n, d in S["models"].items():
            a, b = (n.split(" | ") + ["PHQ-9 at T"])[:2]
            if b not in ("W", "W+Q", "PHQ-9 at T"): continue
            a = {"fedavg": "Shared FedAvg", "personalized": "Per-person fine-tuning", "local": "Local only", E.FALLBACK: "Per-person fine-tuning; SHARED MODEL where no earlier label (fallback)", E.PHQ: "Current PHQ-9 score (questionnaire benchmark, no training)"}.get(a, a)
            o.append(f"| {a} | {b} | {d['auroc']:.3f} ({d['ci95']['auroc'][0]:.3f} to {d['ci95']['auroc'][1]:.3f}) | {d['auprc']:.3f} | {d['sensitivity']:.3f} | {d['specificity']:.3f} | {d['accuracy']:.3f} | {d['balanced_accuracy']:.3f} |")
        o.append("")
    o += ["Thresholds: for each model the cut that maximises sensitivity + specificity - 1 on the internal-holdout visits of the same kind, fixed before evaluation. Federated rows are means of 5 seeds.",
          "Input sets W+H and W+H+Q are in `RESULTS_TABLES.md` of this evaluation.", ""]; return "\n".join(o)


if __name__ == "__main__":
    main()
