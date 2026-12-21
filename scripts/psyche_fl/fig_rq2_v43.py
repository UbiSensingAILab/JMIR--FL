"""RQ2 only: paired AUROC differences for models with features relative to personal history minus the same model without them.
Drawn from the saved result files only; nothing is trained or scored. Usage (system python with matplotlib): python3 fig_rq2_v43.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig3_v43 import GROUPS, P, F, OUT, f3

def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 9}); rows = GROUPS[1][1]; XT = 0.085
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); fig.subplots_adjust(left=0.36, right=0.99, top=0.90, bottom=0.24); ticks = []
    for i, (lab, s, key, _) in enumerate(rows):
        y = -i
        for R, dy, fill in ((P, 0.17, "white"), (F, -0.17, "black")):
            d = R["sets"][s]["paired_differences"][key]["auroc"]; lo, hi = d["ci95"]
            ax.plot([lo, hi], [y + dy, y + dy], color="black", lw=1); ax.plot([d["estimate"]], [y + dy], marker="o", ms=5, mfc=fill, mec="black", ls="none")
        ax.text(XT, y, f"{f3(d['estimate'])} ({f3(lo)} to {f3(hi)})", va="center", ha="left"); ticks.append(y)
    ax.text(XT, 0.95, "Final internal evaluation:\ndifference (95% CI)", fontsize=8.5, va="center", ha="left")
    ax.axvline(0, color="black", lw=0.8, ls="--"); ax.set_yticks(ticks); ax.set_yticklabels([r[0] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(-len(rows) + 0.4, 1.3); ax.set_xlim(-0.16, 0.20); ax.set_xticks([-0.15, -0.10, -0.05, 0, 0.05])
    ax.set_xlabel("Paired difference in AUROC (95% CI)\n← lower with the features          higher with the features →", x=0.40)
    h = [plt.Line2D([], [], marker="o", ms=5, mfc=c, mec="black", color="black", lw=1) for c in ("white", "black")]
    fig.legend(h, ["Development evaluation (validation participants)", "Final internal evaluation (previously evaluated partition)"], frameon=False, loc="lower center", ncol=2, fontsize=8.5)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(-0.16, 0.075); dst = OUT + "manuscript_v43/figure_rq2_personal_history.png"; fig.savefig(dst, dpi=300, facecolor="white"); print(dst)

if __name__ == "__main__": main()
