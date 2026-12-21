"""NetHealth final evaluation (PROTOCOL.md, Amendment 1): trains the 35 already selected FedAvg jobs again with the
unchanged job of scripts/psyche_fl/agp_run.py; the final rows take the place of the validation rows in the scoring step.
  ../../.venv-autogluon/bin/python nh_final_run.py [--workers N]
"""
import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts" / "psyche_fl"))
import agp_run as A

OUT = ROOT / "results" / "nethealth_rq12"; PRIV = ROOT / "research_datasets" / "nethealth_rq12" / "final"
A.PRIV, A.OUT, A.RUNS, A.LOGS, A.WORK, A._D = PRIV, OUT, PRIV / "runs", OUT / "final_logs", PRIV / "work", None


def job(a):
    assert all("nethealth_rq12" in str(p) and "psyche" not in str(p) and "bcs70" not in str(p) for p in (A.PRIV, A.RUNS, A.LOGS, A.WORK)) and "final" in str(A.RUNS) and "final" in str(A.LOGS)
    r = A.job(a); assert len(A._D["y"]) == 629 and (A._D["part"] == 3).sum() == 111
    return r


if __name__ == "__main__":
    assert not A.SMOKE
    for p in (A.RUNS, A.LOGS, A.WORK): p.mkdir(parents=True, exist_ok=True)
    audit = json.loads((OUT / "final_data_audit.json").read_text()); assert hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest() == audit["sha256_data_file"] and "Amendment 1" in (OUT / "PROTOCOL.md").read_text()
    sel = json.loads((OUT / "results.json").read_text())["selection"]; jobs = [(c, sel[c]["fedavg"]["lr"], s) for c in A.CONFIGS for s in A.S.seeds]; jobs = [j for j in jobs if not (A.LOGS / f"{A.tag(*j)}.json").exists()]; print(len(jobs), "jobs", flush=True); t = time.time()
    with ProcessPoolExecutor(max_workers=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1): print(i, *r[:3], f"{r[3]:.0f}s", flush=True)
    print("done", f"{time.time() - t:.0f}s")
