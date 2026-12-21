"""Figure 5 of manuscript v37: paired AUROC differences with one simulated client per participant, development and final
internal evaluation. Drawn from the saved result files only; nothing is trained or scored here.
Usage (from scripts/psyche_fl): python fig5_v37.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = ROOT + "/results/psyche_fl/"
P = json.load(open(OUT + "per_person_newly/results.json")); F = json.load(open(OUT + "per_person_final/results.json"))
LR = "Logistic regression, pooled"; FB = "personalized, shared model where no earlier label"
ROWS = [("Per-person fine-tuning minus shared FedAvg\n(wearable; earlier labels)", "matched", "personalized | W minus fedavg | W"),
        ("Local-only minus shared FedAvg\n(wearable; earlier labels)", "matched", "local | W minus fedavg | W"),
        ("Per-person fine-tuning minus shared FedAvg\n(wearable and earlier PHQ-9; earlier labels)", "matched", "personalized | W+Q minus fedavg | W+Q"),
        ("Shared FedAvg minus pooled logistic regression\n(wearable; earlier labels)", "matched", f"fedavg | W minus {LR} | W"),
        ("Shared FedAvg minus pooled logistic regression\n(wearable; all eligible)", "all", f"fedavg | W minus {LR} | W"),
        ("Shared FedAvg minus pooled logistic regression\n(wearable and earlier PHQ-9; all eligible)", "all", f"fedavg | W+Q minus {LR} | W+Q"),
        ("Shared FedAvg with inputs relative to own history\nminus shared FedAvg (wearable; all eligible)", "all", "fedavg | W+H minus fedavg | W")]


def main():
    plt.rcParams.update({"font.family": "Arial", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 4.6)); n = len(ROWS)
    for i, (lab, s, key) in enumerate(ROWS):
        y = n - 1 - i
        for R, dy, fill, name in ((P, 0.16, "white", "Development evaluation"), (F, -0.16, "black", "Final internal evaluation")):
            d = R["sets"][s]["paired_differences"][key]["auroc"]; lo, hi = d["ci95"]
            ax.plot([lo, hi], [y + dy, y + dy], color="black", lw=1); ax.plot([d["estimate"]], [y + dy], marker="o", ms=5, mfc=fill, mec="black", ls="none", label=name if i == 0 else None)
    ax.axvline(0, color="black", lw=0.8, ls="--"); ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in ROWS][::-1]); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Paired difference in AUROC (95% CI)"); ax.legend(frameon=False, loc="lower left", fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); os.makedirs(OUT + "manuscript_v37", exist_ok=True); dst = OUT + "manuscript_v37/figure5_rq6_differences.png"
    assert not os.path.exists(dst) or "--force" in os.sys.argv, dst + " exists"; fig.savefig(dst, dpi=300); print(dst)


if __name__ == "__main__": main()
