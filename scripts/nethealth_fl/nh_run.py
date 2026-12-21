"""NetHealth repeat of RQ1 and RQ2: runs the original job of scripts/psyche_fl/agp_run.py, unchanged, on the NetHealth file.
Only the data and output folders are redirected; the redirect is set at import (so it also holds in worker
processes) and asserted in every job, so that no PSYCHE-D or BCS70 file can be read as data or written.
  ../../.venv-autogluon/bin/python nh_run.py --smoke      one job with 2 rounds, nothing kept
  ../../.venv-autogluon/bin/python nh_run.py [--workers N]
"""
import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts" / "psyche_fl"))
import agp_run as A

PRIV = ROOT / "research_datasets" / "nethealth_rq12"; OUT = ROOT / "results" / "nethealth_rq12"
A.PRIV, A.OUT, A.RUNS, A.LOGS, A.WORK, A._D = PRIV, OUT, PRIV / "runs", OUT / "logs", PRIV / "work", None


def job(a):
    assert all("nethealth_rq12" in str(p) and "psyche" not in str(p) and "bcs70" not in str(p) for p in (A.PRIV, A.OUT, A.RUNS, A.LOGS, A.WORK))
    r = A.job(a); assert A._D["X_W"].shape[1] == 51 and A._D["X_C"].shape[1] == 29 and A._D["X_Q"].shape[1] == 4 and len(A._D["y"]) == 518
    return r


if __name__ == "__main__":
    for p in (A.RUNS, A.LOGS, A.WORK): p.mkdir(parents=True, exist_ok=True)
    audit = json.loads((OUT / "data_audit.json").read_text()); assert audit["test_participants_in_data_file"] == 0 and hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest() == audit["sha256_data_file"] and (OUT / "PROTOCOL.md").exists()
    if A.SMOKE:
        r = job(("W+C+Q", 0.001, 1)); lg = r[4]; print(json.dumps({"seconds": r[3], "model": lg["model"]["class"], "types": lg["model"]["types"], "n_parameters": lg["fedavg"]["n_parameters"], "fedavg_checks": lg["fedavg"]["checks"], "rows": lg["fedavg"]["local_training_rows"]}, indent=1)); sys.exit()
    (OUT / "settings.json").write_text(json.dumps({"lr_grid": A.LR_GRID, "rounds": A.ROUNDS, "epochs_per_round": A.S.epochs_per_round, "seeds": list(A.S.seeds), "configurations": list(A.CONFIGS), "hyperparameters": A.HP, "n_clients": A.S.n_clients,
                                                    "autogluon": A.agt.__version__, "torch": A.torch.__version__, "job_code": "scripts/psyche_fl/agp_run.py::job, unchanged", "agp_run_sha256": hashlib.sha256(Path(A.__file__).read_bytes()).hexdigest()}, indent=1))
    jobs = [(c, lr, s) for c in A.CONFIGS for lr in A.LR_GRID for s in A.S.seeds]; jobs = [j for j in jobs if not (A.LOGS / f"{A.tag(*j)}.json").exists()]; print(len(jobs), "jobs", flush=True); t = time.time()
    with ProcessPoolExecutor(max_workers=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1): print(i, *r[:3], f"{r[3]:.0f}s", flush=True)
    print("done", f"{time.time() - t:.0f}s")
