"""Figure: AUROC (95% CI) of every model of the final internal evaluation in assessments with earlier labels, as ranked
horizontal bars. The values are read from Table 4 of the manuscript (source file of the v44 build), which holds the
values of results/psyche_fl/per_person_final/results.json; nothing is computed here.   python fig_performance.py OUT.png
"""
import re, sys, zipfile, json
from pathlib import Path
import xml.etree.ElementTree as etree
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
body = etree.fromstring(zipfile.ZipFile(ROOT / "results" / "psyche_fl" / "manuscript_v43" / "shared_v43_source_for_v44.docx").read("word/document.xml")).find(W + "body")
rows = []
for tr in [t for t in body if t.tag == W + "tbl"][3].findall(W + "tr")[1:]:
    c = ["".join(x.text or "" for x in tc.iter(W + "t")).strip() for tc in tr.findall(W + "tc")]
    if c[0] == "Paired differences": break
    m = re.fullmatch(r"(0\.\d{3}) \((0\.\d{3})-(0\.\d{3})\)", c[2]); assert m, c; rows.append((c[0].replace(" (benchmark)", "").replace(", no training", ""), c[1], *map(float, m.groups())))
assert len(rows) == 12
saved = json.loads((ROOT / "results" / "psyche_fl" / "per_person_final" / "results.json").read_text())["sets"]["matched"]["models"]
assert abs(saved["fedavg | W"]["auroc"] - rows[1][2]) < 5e-4 and abs(saved["personalized | W"]["auroc"] - rows[2][2]) < 5e-4 and abs(saved["PHQ-9 score at T (no training)"]["auroc"] - rows[0][2]) < 5e-4
import numpy as np
G = ["Wearable", "Wearable and own history", "Wearable and earlier PHQ-9"]; MODELS = [("Shared FedAvg", "#1f77a8"), ("Per-person fine-tuning", "#74add1"), ("Local-only training", "#c9d6e8"), ("Pooled logistic regression", "#5f6b7a"), ("Pooled LightGBM", "#aab4c0")]
val = {(n, i): (v, lo, hi) for n, i, v, lo, hi in rows}; phq = val["Current PHQ-9 score", "Current PHQ-9 score"]; assert len(val) == 12
plt.rcParams.update({"font.family": "Arial", "font.size": 9.5}); fig, ax = plt.subplots(figsize=(9.4, 4.6)); wbar = 0.155; used = 0
for g, grp in enumerate(G):
    have = [(m, c) for m, c in MODELS if (m, grp) in val]; off = (np.arange(len(have)) - (len(have) - 1) / 2) * wbar
    for (m, c), o in zip(have, off):
        v, lo, hi = val[m, grp]; ax.bar(g + o, v, width=wbar * 0.92, color=c, label=m if m not in ax.get_legend_handles_labels()[1] else None)
        ax.plot([g + o, g + o], [lo, hi], color="black", lw=1); [ax.plot([g + o - 0.03, g + o + 0.03], [e, e], color="black", lw=1) for e in (lo, hi)]; ax.text(g + o, hi + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8); used += 1
assert used == 11
ax.axhline(phq[0], color="#0f3d5c", lw=1.3, ls=(0, (5, 4)), label=f"Current PHQ-9 score, no training ({phq[0]:.3f})"); ax.axhline(0.5, color="#5f6b7a", lw=0.9, ls=":")
ax.text(2.47, 0.505, "chance", fontsize=8, color="#5f6b7a", ha="right", va="bottom"); ax.set_xticks(range(len(G))); ax.set_xticklabels([f"{g} inputs" for g in G], fontsize=10); ax.set_ylim(0.3, 1.0); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("AUROC (95% CI)"); ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left", columnspacing=1.2)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.tick_params(length=3, width=0.8); fig.tight_layout(); out = Path(sys.argv[1]); fig.savefig(out, dpi=300); print(out, used)
