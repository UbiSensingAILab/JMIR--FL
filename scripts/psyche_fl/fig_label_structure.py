"""Figure: label scarcity and class structure of the simulated clients (plain black-and-white bars).
Reads the saved counts only (results/psyche_fl/per_person_review/counts.json, written by ppn_review.py --counts);
no model output and no participant-level file is read.   python fig_label_structure.py OUT.png
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; C = json.loads((ROOT / "results" / "psyche_fl" / "per_person_review" / "counts.json").read_text())
plt.rcParams.update({"font.family": "Arial", "font.size": 9})
f = C["fitting"]; n = f["participants"]; by = f["participants_by_number_of_assessments"]; t = C["test_previously_evaluated"]; w = t["with_earlier_labels"]
A = [("1", by["1"]), ("2", by["2"]), ("3", by["3"])]; assert sum(v for _, v in A) == n == 1243
B = [("Not followed by\na newly elevated\nscore only", f["participants_all_negative"]), ("Followed by\na newly elevated\nscore only", f["participants_all_positive"]), ("Both\nclasses", f["participants_both_classes"])]; assert sum(v for _, v in B) == n
m = t["assessments"]; Cc = [("0", m - w["assessments"]), ("1", w["one_earlier_label"]), ("2", w["two_earlier_labels"])]; assert sum(v for _, v in Cc) == m == 776

BLUE, LIGHT, GREY = "#1f77a8", "#c9d6e8", "#5f6b7a"; one = f["participants_single_class"]; both = f["participants_both_classes"]; assert one + both == n
fig = plt.figure(figsize=(12.4, 3.9)); gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 0.95, 0.95, 1.15]); axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 3])]; leg = fig.add_subplot(gs[0, 2]); leg.axis("off"); leg.set_xlim(0, 1); leg.set_ylim(-1.25, 1.25)
for ax, rows, tot, title, xl, yl in ((axes[0], A, n, "A. Labeled assessments per client", "Eligible assessments held by the client", "Fitting clients"),
                                     (axes[2], Cc, m, "C. Earlier labels per prediction", "Earlier labels of the same person", "Assessments, final internal evaluation")):
    x = range(len(rows)); v = [r[1] for r in rows]; ax.bar(x, v, width=0.62, color=BLUE, edgecolor="none")
    for i, val in zip(x, v): ax.text(i, val + max(v) * 0.02, f"{val}\n({100 * val / tot:.1f}%)", ha="center", va="bottom", fontsize=8.5, linespacing=1.15)
    ax.set_xticks(list(x)); ax.set_xticklabels([r[0] for r in rows]); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_ylim(0, max(v) * 1.24)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(length=3, width=0.8); ax.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
ax = axes[1]; ax.set_title(f"B. Class heterogeneity across {n} fitting clients", loc="left", fontweight="bold", fontsize=10.5, x=-0.12); ax.axis("off")
MID = "#74add1"; neg, pos = B[0][1], B[1][1]; assert neg + pos == one   # 3 groups as the supervisor asked: negative only, positive only, both classes
ax.pie([neg, pos, both], colors=[BLUE, MID, LIGHT], startangle=90, counterclock=False, radius=1.25, wedgeprops=dict(width=0.36, edgecolor="white", linewidth=1.2))
ax.text(0, 0.1, f"{100 * one / n:.1f}%", ha="center", va="center", fontsize=17, fontweight="bold"); ax.text(0, -0.3, "Single class", ha="center", va="center", fontsize=9.5)
for yy, num, lab in ((0.62, one, "Single outcome class"), (-0.66, both, "Both outcome classes")):
    leg.text(0.0, yy, f"{num} clients", fontsize=13, fontweight="bold", va="center"); leg.text(0.0, yy - 0.27, lab, fontsize=10, color=GREY, va="center")
for yy, col, num, lab in ((0.06, BLUE, neg, "negative only"), (-0.18, MID, pos, "positive only"), (-1.2, LIGHT, both, "mixed")):
    leg.plot(0.05, yy, "o", ms=8, color=col, clip_on=False); leg.text(0.15, yy, f"{num} ({100 * num / n:.1f}%) {lab}", fontsize=9.5, va="center")
fig.tight_layout(w_pad=1.6); out = Path(sys.argv[1]); fig.savefig(out, dpi=300); print(out, A, [(a.replace("\n", " "), b) for a, b in B], Cc)
