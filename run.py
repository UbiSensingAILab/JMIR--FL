"""One command to see results.

  python run.py            print the saved results of the study (no data and no training needed)
  python run.py --demo     run the whole primary pipeline on made-up data (about 4 minutes) and print its tables

The made-up data contain no participant; the numbers of the demo show that the code runs and mean nothing else.
Real results cannot be recomputed without the PSYCHE-D data, which are not in this repository (see README.md).
"""
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent
RES = ROOT / "results" / "psyche_fl"
KEEP = {"A": ["Method", "Inputs", "Visits", "Positives", "Sensitivity", "Specificity", "AUROC (95% CI)", "AUPRC"],
        "B": ["Comparison", "Inputs", "AUROC difference (primary)"]}


def table(lines, letter):
    """Rows of 'Table <letter>' of a RESULTS_TABLES.md file, reduced to the columns in KEEP."""
    start = next(i for i, l in enumerate(lines) if l.startswith(f"### Table {letter}."))
    rows = []
    for l in lines[start + 1:]:
        if l.startswith("|"): rows.append([c.strip() for c in l.strip().strip("|").split("|")])
        elif rows: break
    head, body = rows[0], rows[2:]
    idx = [head.index(c) for c in KEEP[letter]]
    return lines[start][4:].strip(), [[head[i] for i in idx]] + [[r[i] for i in idx] for r in body]


def show(path, title):
    lines = path.read_text().splitlines()
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)
    for letter in "AB":
        name, rows = table(lines, letter)
        width = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        print("\n" + name)
        for n, r in enumerate(rows):
            print("  " + "  ".join(c.ljust(w) for c, w in zip(r, width)))
            if n == 0: print("  " + "  ".join("-" * w for w in width))
    print(f"\nInputs: W wearable, H relative to personal history, Q questionnaire and context.\nAll tables: {path.relative_to(ROOT)}")


if "--demo" in sys.argv:
    print("Running the primary pipeline on made-up data (no participant data). This takes about 4 minutes.")
    for script in ("ppn_fl.py", "ppn_eval.py"):
        subprocess.run([sys.executable, script, "--synthetic"], cwd=ROOT / "scripts" / "psyche_fl", check=True)
    show(RES / "per_person_newly" / "synthetic" / "RESULTS_TABLES.md", "DEMO ON MADE-UP DATA: the numbers show that the code runs and mean nothing else")
else:
    show(RES / "per_person_newly" / "RESULTS_TABLES.md", "SAVED RESULTS, development evaluation (validation participants)")
    show(RES / "per_person_final" / "RESULTS_TABLES.md", "SAVED RESULTS, final internal evaluation (previously evaluated test partition, scored once)")
    print("\nThese are the saved results of the study, printed as they are. To watch the code run on made-up data: python run.py --demo")
