"""Participant flow of the primary study (manuscript v43): plain black-and-white line diagram.
Counts are read from results/psyche_fl/manuscript_v43/flow_and_characteristics.json (aggregates written by ppn_flow.py)."""
import os, sys, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "psyche_fl", "manuscript_v43")
F = os.path.join(D, "figure_participant_flow.png")
assert "--force" in sys.argv or not os.path.exists(F), "figure exists; use --force"
f = json.load(open(os.path.join(D, "flow_and_characteristics.json")))["flow"]
r, a, w, e, bp = f["released"], f["with_phq9_score_at_the_target_month"], f["with_a_wearable_record_in_months_T-2_to_T"], f["eligible"], f["by_partition"]
assert (r["participants"], e["participants"], e["assessments"]) == (4948, 2478, 4972)
plt.rcParams.update({"font.family": "Arial"})
fig, ax = plt.subplots(figsize=(11.5, 9.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
def box(x, y, w_, h, title, sub, fs=10, ls="-"):
    ax.add_patch(plt.Rectangle((x, y), w_, h, fill=False, lw=1.3, ec="black", ls=ls))
    ax.text(x + w_ / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs, fontweight="bold")
    ax.text(x + w_ / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.2, linespacing=1.25)
def arrow(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="black", shrinkA=0, shrinkB=0))
n = lambda v: f"{v:,}" if v >= 10000 else str(v)
box(8, 88, 50, 10, "PSYCHE-D data set as released", f"{n(r['participants'])} participants; {n(r['participant_months'])} participant-months")
box(8, 68, 50, 11, "PHQ-9 scores 3 months apart", f"prediction time T at study month 3, 6, or 9 and outcome at T + 3\n{a['participants']} participants; {a['assessments']} assessments")
box(8, 48, 50, 11, "Wearable record in the input window", f"study months T − 2 to T\n{w['participants']} participants; {w['assessments']} assessments")
box(8, 28, 50, 11, "Eligible: PHQ-9 score below 10 at T", f"{e['participants']} participants; {e['assessments']} assessments")
for y1, y2 in ((88, 79), (68, 59), (48, 39)): arrow(33, y1, 33, y2)
ex = ((83.5, f"Excluded: {r['participants'] - a['participants']} participants", "no PHQ-9 score at study month 6, 9, or 12\npaired with a score 3 months earlier"),
      (63.5, f"Excluded: {a['participants'] - w['participants']} participants; {a['assessments'] - w['assessments']} assessments", "no wearable record in the input window"),
      (43.5, f"Excluded: {f['phq9_10_or_higher_at_T_excluded']['participants_left_without_an_eligible_assessment']} participants; {f['phq9_10_or_higher_at_T_excluded']['assessments']} assessments", "PHQ-9 score of 10 or higher at T; a participant is\nexcluded when no assessment remains"))
for y, t, s in ex:
    arrow(33, y, 62, y); box(62, y - 5, 36, 10, t, s, fs=9.2)
ax.plot([33, 33], [28, 23], color="black", lw=1.2); ax.plot([10.5, 89.5], [23, 23], color="black", lw=1.2)
lab = (("fitting", "Fitting", "simulated clients"), ("internal_holdout", "Internal holdout", "selection of settings"), ("reference", "Reference", "scaling of inputs"),
       ("validation", "Validation", "development evaluation"), ("test", "Previously evaluated\npartition", "final internal evaluation"))
for i, (k, t, s) in enumerate(lab):
    x = 1.5 + i * 19.75; q = bp[k]["eligible"]; arrow(x + 9, 23, x + 9, 18)
    ax.add_patch(plt.Rectangle((x, 3), 18, 15, fill=False, lw=1.3, ec="black", ls=(0, (2, 2)) if k == "reference" else "-"))
    ax.text(x + 9, 14.2, t, ha="center", va="center", fontsize=9.4, fontweight="bold", linespacing=1.1)
    ax.text(x + 9, 7.2, f"{s}\n{q['participants']} participants\n{q['assessments']} assessments", ha="center", va="center", fontsize=8.6, linespacing=1.3)
ax.text(35, 25.4, "participants divided once, before eligibility was applied; all assessments of a participant stay in one partition", ha="left", va="center", fontsize=8.4)
fig.savefig(F, dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig); print(F)
