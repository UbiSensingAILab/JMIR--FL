"""Runs the original job of scripts/psyche_fl/agp_run.py, unchanged, on another data file. Only folders are redirected (asserted in every job).
  ../../.venv-autogluon/bin/python md_run.py <private folder under research_datasets> <log folder under results> <configs, comma separated> [--workers N] [--smoke]
"""
import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts" / "psyche_fl"))
import agp_run as A

PRIV = ROOT / "research_datasets" / sys.argv[1]; LOGS = ROOT / "results" / sys.argv[2]; CFGS = sys.argv[3].split(",")
A.PRIV, A.OUT, A.RUNS, A.LOGS, A.WORK, A._D = PRIV, LOGS.parent, PRIV / "runs", LOGS, PRIV / "work", None
SHA = json.loads((PRIV / "data_sha.json").read_text())["sha256"]
SMALL = "--small-batch" in sys.argv

if SMALL:
    import numpy as np, pandas as pd, torch
    from ag_fed_native import HP, sha

    class SmallBatchClient(A.SchemaClient):
        """NativeClient.train with one change, the one of pp_pilot.PilotClient: batch size = min(32, rows of this call).
        AutoGluon's training loader drops an incomplete batch, so with batch size 32 a group with fewer than 32 rows takes no training step at all."""
        def train(self, epochs, rnd, extra=None, own_validation=False):
            m = self.model; ds = self.ds; row = {"round": rnd, "client": self.cid, "rows_fitting": int(len(self.y)), "rows_pseudo": 0}
            if extra is not None and len(extra[1]):
                Xe, ye = extra; ds = m._generate_dataset(X=pd.concat([self.X, Xe], ignore_index=True), y=pd.Series(np.concatenate([self.y, ye]).astype(np.int64)))
                tail = np.asarray(ds.get_labels()).reshape(-1)[len(self.y):]
                row.update(rows_pseudo=int(len(ye)), pseudo_labels_in_training_data=bool(np.array_equal(tail.astype(np.int64), np.asarray(ye).astype(np.int64))), pseudo_positive=int(np.sum(ye)))
            bs = min(HP["batch_size"], len(ds)); before = sha(self.get_weights()); torch.manual_seed(self.seed * 100000 + rnd * 100 + self.cid)
            m._train_net(train_dataset=ds, loss_kwargs=dict(self.loss_kwargs), batch_size=bs, num_epochs=epochs, epochs_wo_improve=None, val_dataset=self.ds_own if own_validation else None, verbosity=0)
            row.update(rows_trained=int(len(ds)), epochs=int(epochs), epoch_kept=int(m.params_trained["num_epochs"]) if own_validation else int(epochs), weights_before=before, weights_after=sha(self.get_weights()))
            self.log.append(row); return row
    A.SchemaClient = SmallBatchClient


def job(a):
    assert all(not any(w in str(p) for w in ("psyche", "bcs70", "nethealth")) for p in (A.PRIV, A.RUNS, A.LOGS, A.WORK)) and str(A.PRIV).startswith(str(ROOT / "research_datasets"))
    return A.job(a)


if __name__ == "__main__":
    assert hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest() == SHA and all(c in A.CONFIGS for c in CFGS)
    for p in (A.RUNS, A.LOGS, A.WORK): p.mkdir(parents=True, exist_ok=True)
    if A.SMOKE:
        r = job((CFGS[-1], 0.001, 1)); lg = r[4]; print(json.dumps({"seconds": r[3], "types": lg["model"]["types"], "n_parameters": lg["fedavg"]["n_parameters"], "fedavg_checks": lg["fedavg"]["checks"], "rows": lg["fedavg"]["local_training_rows"]})); sys.exit()
    (LOGS.parent / f"settings_{LOGS.name}.json").write_text(json.dumps({"lr_grid": A.LR_GRID, "rounds": A.ROUNDS, "epochs_per_round": A.S.epochs_per_round, "seeds": list(A.S.seeds), "configurations": CFGS, "hyperparameters": A.HP, "n_clients": A.S.n_clients,
                    "autogluon": A.agt.__version__, "torch": A.torch.__version__, "job_code": "scripts/psyche_fl/agp_run.py::job, unchanged" + ("; client class replaced by SmallBatchClient (batch size = min(32, rows))" if SMALL else ""), "agp_run_sha256": hashlib.sha256(Path(A.__file__).read_bytes()).hexdigest()}, indent=1))
    jobs = [(c, lr, s) for c in CFGS for lr in A.LR_GRID for s in A.S.seeds]; jobs = [j for j in jobs if not (A.LOGS / f"{A.tag(*j)}.json").exists()]; print(len(jobs), "jobs", flush=True); t = time.time()
    with ProcessPoolExecutor(max_workers=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1): print(i, *r[:3], f"{r[3]:.0f}s", flush=True)
    print("done", f"{time.time() - t:.0f}s")
