"""Figure: supplementary comparison across 5 data sets, paired difference in AUROC (95% CI) when wearable inputs are
added to the other inputs (FedAvg with 5 simulated groups). The values are read from the summary table of the
manuscript (source file of the v44 build), which holds the values of Multimedia Appendix 3; nothing is computed here.
    python fig_forest_datasets.py OUT.png
"""
import re, sys, zipfile
from pathlib import Path
import xml.etree.ElementTree as etree
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
body = etree.fromstring(zipfile.ZipFile(ROOT / "results" / "psyche_fl" / "manuscript_v43" / "shared_v43_source_for_v44.docx").read("word/document.xml")).find(W + "body")
tbl = [t for t in body if t.tag == W + "tbl"][6]; rows = []
num = r"([\u2212-]?\d\.\d{3})"; f = lambda s: float(s.replace("\u2212", "-"))
for tr in tbl.findall(W + "tr")[1:]:
    c = ["".join(x.text or "" for x in tc.iter(W + "t")).strip() for tc in tr.findall(W + "tc")]; hits = re.findall(r"(?:\u0394AUROC|and) " + num + r" \(95% CI " + num + " to " + num + r"\)( in the (validation|test) part)?", c[3]); assert hits, c[3]
    name = c[0].split(" (")[0].replace(" 2011-2014", "")
    for v, lo, hi, _, part in hits: rows.append((name + (f", {part} part" if part else ""), f(v), f(lo), f(hi)))
assert [r[0] for r in rows] == ["PSYCHE-D", "BCS70", "NetHealth, validation part", "NetHealth, test part", "NHANES", "HRV and PHQ-9"], rows
rows = [(dict([("NetHealth, test part", "NetHealth (test)"), ("HRV and PHQ-9", "HRV & PHQ-9")]).get(r[0], r[0]), *r[1:]) for r in rows if r[0] != "NetHealth, validation part"]; assert len(rows) == 5
BLUE, GREY = "#1f77a8", "#5f6b7a"; plt.rcParams.update({"font.family": "Arial", "font.size": 10}); fig, ax = plt.subplots(figsize=(8.4, 4.4)); n = len(rows)
for i, (name, v, lo, hi) in enumerate(rows):
    y = n - 1 - i; ax.plot([lo, hi], [y, y], color=BLUE, lw=2.2, solid_capstyle="butt"); ax.plot(v, y, "o", color=BLUE, ms=10)
    ax.text(0.118, y, f"{v:.3f} ({lo:.3f} to {hi:.3f})".replace("-", "\u2212"), va="center", ha="left", fontsize=9)
ax.axvline(0, color=GREY, lw=1.1, ls=(0, (5, 4))); ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=11.5); ax.set_xlim(-0.25, 0.11); ax.set_ylim(-0.7, n - 0.4)
ax.set_xticks([-0.2, -0.1, 0.0, 0.1]); ax.set_xlabel("Difference in AUROC", fontsize=11.5, fontweight="bold")
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0, pad=150); [t.set_ha("left") for t in ax.get_yticklabels()]; ax.tick_params(axis="x", length=4, width=1)
fig.text(0.03, 0.955, "Effect of adding wearable information", fontsize=12, fontweight="bold", ha="left"); fig.text(0.03, 0.895, "Paired difference in AUROC (95% CI)", fontsize=10.5, color=GREY, ha="left")
fig.text(0.03, 0.025, "Different prediction tasks and baseline input combinations; not an external validation or a pooled estimate.", fontsize=9, color=GREY, ha="left")
fig.subplots_adjust(left=0.30, right=0.76, top=0.84, bottom=0.2); out = Path(sys.argv[1]); fig.savefig(out, dpi=300); print(out); [print(r) for r in rows]
