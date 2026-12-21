"""Per-person training regimes with one network architecture (plain PyTorch; protocol section 4).

Architecture (all regimes): fully connected network, inputs -> 128 -> 128 -> 128 -> 128 -> 2, rectified linear units,
dropout 0.1 during training, cross-entropy loss, plain SGD. It has the layer sizes of the network used in the
five-group study but is written here in PyTorch; it is not an AutoGluon model and is not assumed to equal it.

  fedavg         one shared model. Each round every sampled client (one participant) starts from the global weights,
                 takes LOCAL_STEPS full-batch SGD steps on its own eligible visits and returns the weights; the server
                 averages them weighted by the number of visits.
  personalized   FedAvg followed by local fine-tuning: for an evaluation visit, the global model is trained further on
                 that participant's support visits (earlier eligible visits whose outcome was already observed).
                 Visits without support keep the shared model (cold start, reported separately).
  local          no shared fitted parameters: the seed's initial weights are trained on the support visits only.
Clients are processed together as stacked weight tensors [clients, ...]; `reference_client` is the plain one-client
implementation used by the tests to check that the stacked version gives the same numbers.

Scaling: mean and SD of every input from the features of the reference participants (labels never read); missing
values become 0 after scaling. The same constants are used by every client, regime and benchmark.
Bytes are MODELED payload sizes (float32 weights and one 4-byte visit count), not measured network traffic.

Usage (from scripts/psyche_fl):
  python ppn_fl.py --synthetic                 end-to-end run on made-up data (no participant data)
  python ppn_fl.py --benchmark                 real data, short timing run; needs APPROVAL.json with scope "benchmark"
  python ppn_fl.py --run                       real data, full grid; needs APPROVAL.json with scope "full"
"""
from __future__ import annotations
import json, sys, time
import numpy as np
import torch
import ppn_common as C

HIDDEN, DROPOUT = (128, 128, 128, 128), 0.1
ROUNDS, LOCAL_STEPS, FRACTION = 100, 2, 1.0                    # proposed: cap of 100 rounds, 2 local steps, every client every round
LR_GRID = (0.01, 0.03, 0.1, 0.3)
FT_STEPS = (1, 2, 5, 10)                                       # fine-tuning steps of the personalized regime (same learning rate as the run)
LOCAL_ONLY_STEPS = (5, 20, 50)
CKPT_EVERY = 5                                                 # personalized predictions are computed at rounds 5, 10, ..., 100
torch.set_num_threads(4)


# ------------------------------------------------------------------------------------------------ network
def init(d: int, seed: int) -> list:
    """Initial weights [1, in, out] and biases [1, 1, out] (uniform in +-1/sqrt(in), as torch.nn.Linear)."""
    g = torch.Generator().manual_seed(seed); sizes = (d,) + HIDDEN + (2,); P = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        k = 1 / np.sqrt(a); P += [(torch.rand(1, a, b, generator=g, dtype=torch.float64) * 2 - 1) * k, (torch.rand(1, 1, b, generator=g, dtype=torch.float64) * 2 - 1) * k]
    return P


def n_params(P) -> int: return int(sum(p[0].numel() for p in P))


def forward(P, X, drop=None):
    """P: stacked parameters [K or 1, ...]; X [K, m, d]. drop: generator for dropout masks, or None at inference."""
    h = X
    for i in range(0, len(P), 2):
        h = torch.matmul(h, P[i]) + P[i + 1]
        if i < len(P) - 2:
            h = torch.relu(h)
            if drop is not None: h = h * (torch.rand(h.shape, generator=drop, dtype=h.dtype) >= DROPOUT) / (1 - DROPOUT)
    return h


def loss_per_client(P, X, y, mask, drop=None):
    """Mean cross-entropy over each client's own rows. X [K, m, d], y [K, m], mask [K, m] (1 = real row)."""
    lp = torch.log_softmax(forward(P, X, drop), -1); ce = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return (ce * mask).sum(1) / mask.sum(1).clamp(min=1)


def local_train(P0, X, y, mask, lr, steps, drop):
    """`steps` full-batch SGD steps for every client at once; clients do not interact. Returns stacked weights."""
    K = X.shape[0]; P = [p.expand(K, *p.shape[1:]).clone().requires_grad_(True) for p in P0]
    for _ in range(steps):
        g = torch.autograd.grad(loss_per_client(P, X, y, mask, drop).sum(), P)
        P = [(p - lr * gi).detach().requires_grad_(True) for p, gi in zip(P, g)]
    return [p.detach() for p in P]


def reference_client(P0, X, y, lr, steps):
    """One client, ordinary torch code without dropout (test oracle for local_train)."""
    P = [p[0].clone().requires_grad_(True) for p in P0]
    for _ in range(steps):
        h = X
        for i in range(0, len(P), 2):
            h = h @ P[i] + P[i + 1][0]
            if i < len(P) - 2: h = torch.relu(h)
        loss = torch.nn.functional.cross_entropy(h, y); g = torch.autograd.grad(loss, P)
        P = [(p - lr * gi).detach().requires_grad_(True) for p, gi in zip(P, g)]
    return [p.detach() for p in P]


def predict(P, X: np.ndarray) -> np.ndarray:
    """Probability of the positive class. P [1, ...] with X [n, d], or P [K, ...] with X [K, m, d]."""
    with torch.no_grad():
        X = torch.as_tensor(X); X = X.unsqueeze(0) if X.dim() == 2 else X
        return torch.softmax(forward(P, X), -1)[..., 1].squeeze(0).numpy()


# ------------------------------------------------------------------------------------------------ data
def scaler(D, inputs):
    """Mean and SD from the reference participants' eligible visits (features only)."""
    X = C.matrix(D, inputs); r = C.eligible(D) & (D["part"] == C.REF); assert r.sum() > 1
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); mu = np.nanmean(X[r], 0); sd = np.nanstd(X[r], 0)
    mu = np.where(np.isnan(mu), 0.0, mu); sd = np.where(np.isnan(sd) | (sd < 1e-12), 1.0, sd)
    return mu, sd


def scaled(D, inputs, mu_sd=None):
    mu, sd = mu_sd or scaler(D, inputs); Z = (C.matrix(D, inputs) - mu) / sd; return np.where(np.isnan(Z), 0.0, Z)


def stack(Z, y, groups: list):
    """Pad groups of row indices to [K, m, d], [K, m], [K, m]. Padding rows are zeros with mask 0."""
    K, m = len(groups), max(1, max((len(g) for g in groups), default=1)); X = np.zeros((K, m, Z.shape[1])); Y = np.zeros((K, m), np.int64); M = np.zeros((K, m))
    for i, g in enumerate(groups):
        X[i, :len(g)] = Z[g]; Y[i, :len(g)] = y[g]; M[i, :len(g)] = 1
    return torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(M)


def clients_of(D) -> list:
    """One client per fitting participant: all eligible visits of that participant, and of nobody else."""
    m = C.eligible(D) & (D["part"] == C.FIT); by = {}
    for i in np.flatnonzero(m): by.setdefault(int(D["pidx"][i]), []).append(int(i))
    return [np.array(by[p]) for p in sorted(by)]


# ------------------------------------------------------------------------------------------------ regimes
def aggregate(Pk, n):
    """Average of stacked client weights, weighted by the number of visits."""
    w = torch.as_tensor(np.asarray(n, float)); w = w / w.sum()
    return [(p * w.view(-1, 1, 1)).sum(0, keepdim=True) for p in Pk]


def modeled_bytes(n_par, n_clients, sampled_per_round, rounds):
    down = n_par * 4; up = n_par * 4 + 4
    return {"basis": "MODELED payload: float32 weights (4 bytes each) and a 4-byte visit count; no transport overhead, no compression", "weights": n_par,
            "download_per_client_per_round": down, "upload_per_client_per_round": up, "final_download_per_client": down,
            "total_upload": int(sum(sampled_per_round[:rounds]) * up), "total_download": int(sum(sampled_per_round[:rounds]) * down + n_clients * down),
            "mean_upload_per_client": float(sum(sampled_per_round[:rounds]) * up / n_clients), "mean_download_per_client": float(sum(sampled_per_round[:rounds]) * down / n_clients + down)}


def run(D, inputs, lr, seed, rounds=ROUNDS, local_steps=LOCAL_STEPS, fraction=FRACTION, mu_sd=None, quiet=True) -> dict:
    """One job: FedAvg for `rounds` rounds, personalized predictions at checkpoints, local-only predictions.
    Predictions are stored for the eligible visits of the internal holdout and of the validation participants."""
    t0 = time.time(); Z = scaled(D, inputs, mu_sd); y = D["y"]; el = C.eligible(D); sup = C.supports(D["pidx"], D["T"], el)
    groups = clients_of(D); Xc, Yc, Mc = stack(Z, y, groups); n = np.array([len(g) for g in groups]); K = len(groups)
    ev = np.flatnonzero(el & np.isin(D["part"], (C.INNER, C.VAL))); has = np.array([len(sup[i]) > 0 for i in ev]); Zev = Z[ev]
    Xs, Ys, Ms = stack(Z, y, [sup[i] for i in ev[has]]); Xq = torch.as_tensor(Z[ev[has]]).unsqueeze(1)                     # one model per supported evaluation visit
    P = init(Z.shape[1], seed); P_init = [p.clone() for p in P]; drop = torch.Generator().manual_seed(10_000 + seed); samp = np.random.default_rng(20_000 + seed)
    pred = np.full((rounds + 1, len(ev)), np.nan); pred[0] = predict(P, Zev); ck = list(range(CKPT_EVERY, rounds + 1, CKPT_EVERY))
    pers = np.full((len(ck), len(FT_STEPS), len(ev)), np.nan); sampled = []; drift = []

    def adapt(P0, steps):
        out = np.full(len(ev), np.nan)
        if has.any(): out[has] = predict(local_train(P0, Xs, Ys, Ms, lr, steps, None), Xq)[:, 0]                             # no dropout when adapting on 1 or 2 visits
        return out
    for r in range(1, rounds + 1):
        idx = np.arange(K) if fraction >= 1 else np.sort(samp.choice(K, max(1, int(round(fraction * K))), replace=False)); sampled.append(len(idx))
        Pk = local_train(P, Xc[idx], Yc[idx], Mc[idx], lr, local_steps, drop); newP = aggregate(Pk, n[idx])
        drift.append(float(sum(((a - b) ** 2).sum() for a, b in zip(newP, P)) ** 0.5)); P = newP; pred[r] = predict(P, Zev)
        if not np.isfinite(pred[r]).all(): pred[r:] = np.nan; break
        if r in ck:
            for j, s in enumerate(FT_STEPS): pers[ck.index(r), j] = adapt(P, s)
        if not quiet and r % 10 == 0: print(f"  round {r} {time.time() - t0:.0f}s", flush=True)
    local = np.stack([adapt(P_init, s) for s in LOCAL_ONLY_STEPS])
    return {"inputs": inputs, "lr": lr, "seed": seed, "rows": ev, "has_support": has, "pred_fedavg": pred, "pred_personalized": pers, "checkpoint_rounds": np.array(ck), "pred_local": local,
            "log": {"clients": K, "client_visits": int(n.sum()), "single_class_clients": int(sum(len(set(y[g])) == 1 for g in groups)), "sampled_per_round": sampled, "global_step_norm_by_round": drift,
                    "rounds": rounds, "local_steps": local_steps, "fraction": fraction, "n_inputs": int(Z.shape[1]), "seconds": time.time() - t0,
                    "bytes": modeled_bytes(n_params(P), K, sampled, rounds), "evaluation_visits": int(len(ev)), "evaluation_visits_with_support": int(has.sum()),
                    "local_only_bytes": 0, "personalized_extra_bytes": 0}}


def save(res, folder):
    folder.mkdir(parents=True, exist_ok=True); tag = f"{res['inputs'].replace('+', '')}_lr{res['lr']}_s{res['seed']}"
    np.savez_compressed(folder / f"{tag}.npz", **{k: v for k, v in res.items() if isinstance(v, np.ndarray)}); return tag


def grid(D, folder, inputs=tuple(C.INPUTS), lrs=LR_GRID, seeds=C.SEEDS, **kw):
    logs = {}
    for inp in inputs:
        ms = scaler(D, inp)
        for lr in lrs:
            for s in seeds:
                tag = f"{inp.replace('+', '')}_lr{lr}_s{s}"; lf = folder / f"{tag}.log.json"
                if lf.exists() and (folder / f"{tag}.npz").exists(): logs[tag] = json.loads(lf.read_text()); print(tag, "already done", flush=True); continue   # a stopped grid resumes; a finished job is never recomputed
                res = run(D, inp, lr, s, mu_sd=ms, **kw); assert save(res, folder) == tag; lf.write_text(json.dumps(res["log"])); logs[tag] = res["log"]; print(tag, f"{res['log']['seconds']:.0f}s", flush=True)
    return logs


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--synthetic" in a:
        D = C.load(True); out = C.PRIV / "synthetic" / "runs"; logs = grid(D, out, lrs=(0.03, 0.1, 0.3), seeds=(1, 2), rounds=40)
        (C.OUT / "synthetic").mkdir(parents=True, exist_ok=True); (C.OUT / "synthetic" / "run_logs.json").write_text(json.dumps(logs, indent=1)); print("synthetic grid written (no participant data)")
    elif "--benchmark" in a:
        C.approved("benchmark"); D = C.load(); t = {}
        for inp in C.PRIMARY_INPUTS:
            res = run(D, inp, 0.1, 1, rounds=10, quiet=False); t[inp] = {"seconds_for_10_rounds": res["log"]["seconds"], "clients": res["log"]["clients"], "bytes": res["log"]["bytes"]}
        n_jobs = len(C.INPUTS) * len(LR_GRID) * len(C.SEEDS); t["estimate_hours_full_grid_serial"] = float(np.mean([v["seconds_for_10_rounds"] for v in t.values()]) * ROUNDS / 10 * n_jobs / 3600)
        (C.OUT / "benchmark.json").write_text(json.dumps(t, indent=1)); print(json.dumps(t, indent=1))                      # timings only: no prediction is saved or scored
    elif "--run" in a:
        C.approved("full"); D = C.load(); logs = grid(D, C.PRIV / "runs"); (C.OUT / "run_logs.json").write_text(json.dumps(logs, indent=1))
    else:
        print(__doc__)
