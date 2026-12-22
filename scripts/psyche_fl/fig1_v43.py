"""Figure 1 of manuscript v43: participants who build the shared model, participants who select its settings, and
new participants to whom the frozen model is applied. Plain black-and-white line diagram. No data are read; the
counts are those of Table 2 of the manuscript."""
import os, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "psyche_fl", "manuscript_v43")
F = os.path.join(D, "figure1_design.png")
assert "--force" in sys.argv or not os.path.exists(F), "figure exists; use --force"
plt.rcParams.update({"font.family": "Arial"})
fig, ax = plt.subplots(figsize=(11.5, 9.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
def box(x, y, w, h, title, sub=None, fs=10, ls="-", split=0.70):
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, lw=1.3, ec="black", ls=ls))
    if sub:
        ax.text(x + w / 2, y + h * split, title, ha="center", va="center", fontsize=fs, fontweight="bold")
        ax.text(x + w / 2, y + h * (split - 0.40), sub, ha="center", va="center", fontsize=fs - 1.4, linespacing=1.25)
    else: ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold")
def arrow(x1, y1, x2, y2, style="-|>"): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, lw=1.2, color="black", shrinkA=0, shrinkB=0))
def line(xs, ys): ax.plot(xs, ys, color="black", lw=1.2)
def frame(x, y, w, h, label):
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, lw=0.9, ec="black", ls=(0, (4, 3))))
    ax.text(x + 1.2, y + h - 2.2, label, ha="left", va="center", fontsize=10.5, fontweight="bold")
# ---- A. construction of the shared model
frame(1, 4, 35, 95, "A. Construction of the shared model")
ax.text(2.2, 92.6, "training participants", fontsize=9, va="center")
box(4, 78, 29, 11, "Fitting participants (n=1243)", "one simulated client each,\n1 to 3 eligible assessments")
arrow(18.5, 78, 18.5, 71, style="<|-|>"); ax.text(20, 74.5, "weights, each round", fontsize=8.4, va="center")
box(4, 61, 29, 10, "Server: federated averaging", "100 rounds; every client in every round")
arrow(18.5, 61, 18.5, 54); ax.text(20, 57.5, "model of each round", fontsize=8.4, va="center")
box(4, 41, 29, 13, "Internal holdout participants (n=318)", "not clients; selection of learning rate,\nround, number of steps, and cutoffs", fs=9.6)
arrow(18.5, 41, 18.5, 34)
box(4, 24, 29, 10, "Frozen shared FedAvg model", "selected round; not changed afterward")
box(4, 8, 29, 9, "Reference participants (n=167)", "scaling of inputs only; outcomes not read", fs=9.2, ls=(0, (2, 2)))
# ---- B. application to new participants
frame(39, 4, 60, 95, "B. Application of the frozen model to new participants")
ax.text(40.2, 92.6, "evaluation participants; none of them was a client or a holdout participant", fontsize=9, va="center")
box(42, 72, 24, 17, "Evaluation participants", "development evaluation:\nvalidation participants (n=361)\nfinal internal evaluation: previously\nevaluated partition (n=389)", fs=9.8, split=0.80)
arrow(66, 80.5, 71, 80.5)
box(71, 72, 25, 17, "Their earlier labeled\nassessments", "eligible assessments whose outcome\nwas observed by the prediction\ntime T; used for local adaptation only", fs=9.8, split=0.76)
# frozen model enters from A
line([33, 37.5], [29, 29]); line([37.5, 37.5], [29, 62]); line([37.5, 64], [62, 62])
arrow(50, 62, 50, 56); arrow(64, 62, 64, 56)
ax.text(40.5, 64, "frozen shared model", fontsize=8.6, va="center")
arrow(73, 72, 73, 56); arrow(87, 72, 87, 56); ax.text(74, 66.5, "local adaptation", fontsize=8.6, va="center")
box(42, 42, 17, 14, "Shared FedAvg", "frozen model\napplied unchanged", fs=9.6, split=0.74)
box(61, 42, 17, 14, "Per-person\nfine-tuning", "copy of the frozen model\ntrained further on the\nearlier labeled assessments", fs=9.6, split=0.80)
box(80, 42, 17, 14, "Local-only\ntraining", "initial weights trained on\nthe earlier labeled\nassessments alone", fs=9.6, split=0.80)
for x in (50.5, 69.5, 88.5): arrow(x, 42, x, 35)
box(42, 26, 55, 9, "Prediction for the participant’s assessment at T", "wearable step and sleep summaries; PHQ-9 score below 10 at T")
arrow(69.5, 26, 69.5, 19); ax.text(71, 22.5, "compared with", fontsize=8.6, va="center")
box(42, 8, 55, 11, "Subsequent outcome: PHQ-9 score of 10 or higher at T + 3 months", "newly elevated score; not known when the prediction is made,\nand used only to score that prediction", fs=9.8)
fig.savefig(F, dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig); print(F)
