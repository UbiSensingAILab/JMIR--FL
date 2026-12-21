"""Figure 2 of manuscript v41: as fig_v38.py, with the intended input window separated from the unverified timing of the 84 regression-derived quantities. No data are read."""
import os, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "psyche_fl", "manuscript_v41"); F2 = os.path.join(D, "figure2_timing.png")
plt.rcParams.update({"font.family": "Arial"})
def tools(ax):
    def box(x, y, w, h, title, sub=None, fs=10.5, ls="-"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, lw=1.3, ls=ls, color="black"))
        if sub: ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, fontweight="bold"); ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=fs - 1.6)
        else: ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold")
    def arrow(x1, y1, x2, y2, style="-|>"): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, lw=1.2, color="black", shrinkA=0, shrinkB=0))
    return box, arrow
fig, ax = plt.subplots(figsize=(10, 5.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off"); box, arrow = tools(ax)
X = {"earlier": 8, "T-3": 30, "T-2": 46, "T-1": 56, "T": 66, "T+3": 90}; y0 = 24
ax.plot([4, 97], [y0, y0], color="black", lw=1.3)
for k_, lab in (("T-3", "T − 3"), ("T-2", "T − 2"), ("T-1", "T − 1"), ("T", "T"), ("T+3", "T + 3")):
    ax.plot([X[k_], X[k_]], [y0 - 1, y0 + 1], color="black", lw=1.3); ax.text(X[k_] + 0.8, y0 - 3, lab, fontsize=10, va="center")
ax.text(X["T+3"] + 0.8, y0 - 6, "study month", fontsize=9, va="center"); ax.text(6, y0 - 3, "earlier months", fontsize=9, va="center")
ax.plot([X["T"], X["T"]], [y0, 50], color="black", lw=1.2, ls="--"); ax.text(X["T"] + 1, 49.5, "prediction time", fontsize=9.5, va="center")
box(36, 40, 30, 7, "Wearable (W)", "intended window: study months T − 2 to T", fs=10)
box(6, 29, 60, 7, "Own history (H)", "most recent monthly value minus the mean of the person’s earlier months", fs=10)
box(78, 31, 20, 9, "Outcome", "PHQ-9 ≥ 10 at T + 3", fs=10); arrow(X["T+3"], 31, X["T+3"], y0)
box(18, 6, 24, 9, "Questionnaire (Q)", "PHQ-9 at T − 3 (secondary input)", fs=9.6); arrow(X["T-3"], 15, X["T-3"], y0)
box(54, 6, 24, 9, "PHQ-9 at T", "below 10: assessment is eligible\n(score is a secondary input, Q)", fs=9.6); arrow(X["T"], 15, X["T"], y0)
ax.text(50, 1.6, "Not verified: for 84 of the 111 wearable quantities (derived by regression), the release does not document the fitting window,\nso whether a monthly value includes days after the questionnaire of that month is unknown.", ha="center", va="center", fontsize=8.6, style="italic")
fig.savefig(F2, dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig); print(F2)
