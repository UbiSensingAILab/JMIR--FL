"""Figure 3 (v43 redraw): paired AUROC differences grouped by research question. Drawn from the saved result files only; nothing is trained or scored.
Usage (from scripts/psyche_fl, system python with matplotlib): python3 fig3_v43.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.transforms

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = ROOT + "/results/psyche_fl/"
P = json.load(open(OUT + "per_person_newly/results.json")); F = json.load(open(OUT + "per_person_final/results.json"))
LR = "Logistic regression, pooled"
GROUPS = [("RQ1: personalized models compared with shared FedAvg (assessments with earlier labels)", [
              ("Per-person fine-tuning minus shared FedAvg\nwearable inputs (main comparison)", "matched", "personalized | W minus fedavg | W", True),
              ("Local-only training minus shared FedAvg\nwearable inputs", "matched", "local | W minus fedavg | W", False),
              ("Per-person fine-tuning minus shared FedAvg\nwearable and earlier PHQ-9 inputs", "matched", "personalized | W+Q minus fedavg | W+Q", False)]),
          ("RQ2: with features relative to personal history minus without them", [
              ("Shared FedAvg\nall eligible assessments", "all", "fedavg | W+H minus fedavg | W", False),
              ("Shared FedAvg\nassessments with personal history available", "history", "fedavg | W+H minus fedavg | W", False),
              ("Shared FedAvg\nassessments with earlier labels", "matched", "fedavg | W+H minus fedavg | W", False),
              ("Per-person fine-tuning\nassessments with earlier labels", "matched", "personalized | W+H minus personalized | W", False),
              ("Local-only training\nassessments with earlier labels", "matched", "local | W+H minus local | W", False)]),
          ("RQ3: shared FedAvg compared with pooled logistic regression", [
              ("Wearable inputs\nassessments with earlier labels", "matched", f"fedavg | W minus {LR} | W", False),
              ("Wearable inputs\nall eligible assessments", "all", f"fedavg | W minus {LR} | W", False),
              ("Wearable and earlier PHQ-9 inputs\nall eligible assessments", "all", f"fedavg | W+Q minus {LR} | W+Q", False)])]
f3 = lambda v: f"{v:.3f}".replace("-", "−")

def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 9})
    fig, ax = plt.subplots(figsize=(9.6, 8.6)); fig.subplots_adjust(left=0.40, right=0.99, top=0.97, bottom=0.125); BT = matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData); y = 0.0; ticks, labs, bold = [], [], []; XT = 0.09
    for g, rows in GROUPS:
        ax.text(0.02, y, g, fontsize=9.5, fontweight="bold", va="center", ha="left", transform=BT); y -= 0.85
        for lab, s, key, main_row in rows:
            for R, dy, fill in ((P, 0.17, "white"), (F, -0.17, "black")):
                d = R["sets"][s]["paired_differences"][key]["auroc"]; lo, hi = d["ci95"]
                ax.plot([lo, hi], [y + dy, y + dy], color="black", lw=1.8 if main_row else 1); ax.plot([d["estimate"]], [y + dy], marker="o", ms=6 if main_row else 5, mfc=fill, mec="black", ls="none")
            ax.text(XT, y, f"{f3(d['estimate'])} ({f3(lo)} to {f3(hi)})", va="center", ha="left", fontsize=9, fontweight="bold" if main_row else "normal")
            ticks.append(y); labs.append(lab); bold.append(main_row); y -= 1.0
        y -= 0.25
    ax.text(XT, 0, "Final internal evaluation:\ndifference (95% CI)", fontsize=8.5, va="center", ha="left")
    ax.axvline(0, color="black", lw=0.8, ls="--", ymax=0.955); ax.set_yticks(ticks); ax.set_yticklabels(labs)
    for t, b in zip(ax.get_yticklabels(), bold): t.set_fontweight("bold" if b else "normal")
    ax.set_ylim(y + 0.6, 0.6); ax.set_xlim(-0.30, 0.26); ax.set_xticks([-0.25, -0.20, -0.15, -0.10, -0.05, 0, 0.05]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Paired difference in AUROC (95% CI)\n← first-named model lower          first-named model higher →", x=0.56)
    h = [plt.Line2D([], [], marker="o", ms=5, mfc=c, mec="black", color="black", lw=1) for c in ("white", "black")]
    fig.legend(h, ["Development evaluation (validation participants)", "Final internal evaluation (previously evaluated partition)"], frameon=False, loc="lower center", ncol=2, fontsize=8.5)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(-0.30, 0.08)
    os.makedirs(OUT + "manuscript_v43", exist_ok=True); dst = OUT + "manuscript_v43/figure3_differences.png"; fig.savefig(dst, dpi=300, facecolor="white"); print(dst)

if __name__ == "__main__": main()
