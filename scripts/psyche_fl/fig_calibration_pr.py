"""Figure: calibration and precision-recall curves, DEVELOPMENT evaluation (all eligible assessments of the validation
participants, wearable inputs). Panel A: shared FedAvg and per-person fine-tuning, original predictions and predictions
recalibrated with the intercept and slope fitted per seed in the internal holdout (the rule of ppn_support.py).
Panel B: shared FedAvg, per-person fine-tuning, pooled logistic regression, and the current PHQ-9 score.
Saved development predictions only: no federated model is retrained, the pooled benchmark is refitted as in
ppn_support.py and must equal the saved results, and the previously evaluated partition is not read.
    python fig_calibration_pr.py OUT.png   (from scripts/psyche_fl)
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import ppn_common as C, ppn_eval as E, ppn_support as SP
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

warnings.simplefilter("ignore")
D = C.load(); sel = E.select(E.load_runs(C.PRIV / "runs", D), D); saved = json.loads((C.OUT / "results.json").read_text()); rows = sel["W"]["rows"]; part = D["part"][rows]; val = part == C.VAL; hold = part == C.INNER
yy = D["y"][rows]; y = yy[val]; base = E.baselines(D, rows); sm = saved["sets"]["all"]["models"]; assert int(val.sum()) == saved["sets"]["all"]["visits"] == 729 and int(y.sum()) == 94
FED = {"Shared FedAvg": (sel["W"]["fedavg"]["pred"], "fedavg | W", "o", "#1f77a8"), "Per-person fine-tuning": (sel["W"]["personalized"]["pred"], "personalized, shared model where no earlier label | W", "s", "#74add1")}
phq = [p for k, p in ((k, v["pred"]) for k, v in base.items() if k.startswith("PHQ-9 score at T"))]; assert len(phq) == 1
PR = {"Shared FedAvg": (FED["Shared FedAvg"][0], "fedavg | W", "-", "#1f77a8"), "Per-person fine-tuning": (FED["Per-person fine-tuning"][0], FED["Per-person fine-tuning"][1], "-", "#74add1"),
      "Pooled logistic regression": (base["Logistic regression, pooled | W"]["pred"], "Logistic regression, pooled | W", "--", "#5f6b7a"), "Current PHQ-9 score, no training": (phq[0], "PHQ-9 score at T (no training)", "-.", "#0f3d5c")}
plt.rcParams.update({"font.family": "Arial", "font.size": 9}); fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.2)); grid = np.linspace(0, 1, 201); info = {}
BLUE, LIGHT, GREY, ORANGE = "#1f77a8", "#8fb8d6", "#5f6b7a", "#74add1"
a.plot([0, 0.4], [0, 0.4], color=GREY, lw=1, ls=(0, (5, 4))); a.text(0.30, 0.335, "Ideal calibration", color=GREY, fontsize=9, ha="center", va="bottom", rotation=43)
curve = lambda P: np.mean([[[p[c].mean(), y[c].mean()] for c in np.array_split(np.argsort(p, kind="stable"), 10)] for p in P], 0)
for name, (preds, key, mk, col) in FED.items():
    pv = [p[val] for p in preds]; assert abs(np.mean([E.auroc(y, p) for p in pv]) - sm[key]["auroc"]) < 1e-9
    ab = [SP.fit(SP.logit(p[hold]), yy[hold]) for p in preds]; rc = [SP.expit(a0 + b0 * SP.logit(p)) for p, (a0, b0) in zip(pv, ab)]; assert all(np.isfinite(a0) for a0, _ in ab)
    o = curve(pv); r = curve(rc); a.plot(o[:, 0], o[:, 1], color=col, lw=1.3, ls="-", marker=mk, ms=4.6, mfc=col, label=f"{name}, original"); a.plot(r[:, 0], r[:, 1], color=col, lw=1.3, ls="--", marker=mk, ms=4.6, mfc="white", label=f"{name}, recalibrated")
for name, (preds, key, ls, col) in PR.items():
    pv = [np.asarray(p, float)[val] for p in preds]; ap = float(np.mean([average_precision_score(y, p) for p in pv])); assert abs(np.mean([E.auroc(y, p) for p in pv]) - sm[key]["auroc"]) < 1e-9 and abs(ap - sm[key]["auprc"]) < 1e-6, (name, ap, sm[key]["auprc"])
    cur = []
    for p in pv:
        pr, rc_, _ = precision_recall_curve(y, p); o = np.argsort(rc_, kind="stable"); cur.append(np.maximum.accumulate(pr[o][::-1])[::-1][np.searchsorted(rc_[o], grid, side="left").clip(0, len(o) - 1)])
    b.plot(grid[1:], np.mean(cur, 0)[1:], color=col, lw=1.4, ls=ls, label=f"{name} (AUPRC {ap:.3f})"); info[name] = round(ap, 3)
b.axhline(y.mean(), color=GREY, lw=1, ls=(0, (5, 4))); b.text(0.98, y.mean() - 0.015, f"Prevalence: {100 * y.mean():.1f}%", ha="right", va="top", fontsize=9, color=GREY)
a.set_xlim(0, 0.4); a.set_ylim(0, 0.4); a.set_xlabel("Predicted probability"); a.set_ylabel("Observed probability"); a.legend(frameon=False, fontsize=8, loc="upper left"); a.set_title("A. Calibration curve", loc="left", fontweight="bold", fontsize=11)
b.set_xlim(0, 1); b.set_ylim(0, 1); b.set_xlabel("Recall"); b.set_ylabel("Precision"); b.legend(frameon=False, fontsize=8, loc="upper right"); b.set_title("B. Precision-recall curve", loc="left", fontweight="bold", fontsize=11)
for ax in (a, b):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(length=3, width=0.8)
fig.tight_layout(w_pad=2.5); out = Path(sys.argv[1]); fig.savefig(out, dpi=300); print(out, info)
