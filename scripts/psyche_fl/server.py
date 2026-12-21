"""Central AI server and clients. The server never receives participant-level training data.

Client  : private data, local preprocessing (scaling with the federated statistics), local model, local training.
Server  : global model; sample-weighted weight aggregation (FedAvg); prediction aggregation, pseudo-label
          generation and selection (DCFed); optional global model trained on the aggregated predictions (adaptation).
"""
from __future__ import annotations
import time
import numpy as np
from config import S
import model as M


def entropy(p: np.ndarray) -> np.ndarray:
    """Binary entropy of a predicted probability (thesis Eq. 4.3; one prediction per example, so Eq. 4.4 is the value itself)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def iou(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    """Intersection over union of predicted and true positives (the performance value of Eq. 4.1), threshold 0.5."""
    pred = p >= thr; den = (pred | (y == 1)).sum()
    return float((pred & (y == 1)).sum() / den) if den else 0.0


class Client:
    def __init__(self, cid: int, X_raw, y, Xval_raw, yval, seed: int):
        self.cid, self.X_raw, self.y, self.Xval_raw, self.yval = cid, X_raw, y.astype(np.float64), Xval_raw, yval
        self.rng = np.random.default_rng(seed * 1000 + cid)
        self.X = self.Xval = self.Xref = None
        self.model = self.opt = None
        self.train_seconds = 0.0

    # ---- local preprocessing --------------------------------------------------------------------------------
    def statistics(self):
        """Per-feature count, sum and sum of squares of the client's own training values (no row leaves the client)."""
        ok = ~np.isnan(self.X_raw); z = np.where(ok, self.X_raw, 0.0)
        return ok.sum(0).astype(np.float64), z.sum(0), (z ** 2).sum(0)

    def scale(self, mean, sd):
        self.mean, self.sd = mean, sd
        self.X = np.nan_to_num((self.X_raw - mean) / sd); self.Xval = np.nan_to_num((self.Xval_raw - mean) / sd)

    def receive_reference(self, Xref_raw):
        self.Xref = np.nan_to_num((Xref_raw.astype(np.float64) - self.mean) / self.sd)

    # ---- local model -----------------------------------------------------------------------------------------
    def new_model(self, n_in: int, init_seed: int, lr: float):
        self.model = M.build_model(n_in, init_seed); self.opt = M.make_optimizer(self.model, lr)

    def fit(self, epochs: int, extra=None, fresh_lr: float | None = None):
        """Train on the private data, optionally joined with pseudo-labelled reference examples (X, y)."""
        if fresh_lr is not None:
            self.opt = M.make_optimizer(self.model, fresh_lr)
        X, y = self.X, self.y
        if extra is not None and len(extra[1]):
            X = np.vstack([X, extra[0]]); y = np.concatenate([y, extra[1]])
        dt = M.train(self.model, X, y, epochs, self.opt, self.rng)
        self.train_seconds += dt
        return dt


    def fit_early(self, max_epochs: int):
        """Local training with early stopping: after every `check_every_epochs` epochs the model is scored on the
        client's own validation participants and the best state is restored at the end."""
        import copy
        from metrics import auroc
        best, state, used = -1.0, None, 0
        for e in range(0, max_epochs, S.check_every_epochs):
            self.fit(S.check_every_epochs)
            a = auroc(self.yval, M.predict(self.model, self.Xval))
            if a > best: best, state, used = a, copy.deepcopy(self.model.state_dict()), e + S.check_every_epochs
        self.model.load_state_dict(state)
        return used


class Server:
    def __init__(self, n_in: int, init_seed: int, lr: float):
        self.n_in = n_in
        self.model = M.build_model(n_in, init_seed)
        self.opt = M.make_optimizer(self.model, lr)
        self.rng = np.random.default_rng(init_seed + 7)
        self.seconds = 0.0

    # ---- scaling statistics (both methods) -------------------------------------------------------------------
    def combine_statistics(self, stats):
        n = sum(s[0] for s in stats); s1 = sum(s[1] for s in stats); s2 = sum(s[2] for s in stats)
        n = np.maximum(n, 1.0); mean = s1 / n
        return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 0)) + 1e-9

    # ---- FedAvg ----------------------------------------------------------------------------------------------
    def aggregate_weights(self, client_weights: list, sizes: list):
        t0 = time.perf_counter()
        p = np.asarray(sizes, np.float64); p /= p.sum()
        new = [sum(pi * w[k].astype(np.float64) for pi, w in zip(p, client_weights)).astype(np.float32)
               for k in range(len(client_weights[0]))]
        M.set_weights(self.model, new)
        self.seconds += time.perf_counter() - t0

    # ---- DCFed (Algorithm 1, lines 14-21) --------------------------------------------------------------------
    def aggregate_predictions(self, P, U, perf, sizes):
        """P, U: clients x reference examples. Returns the aggregated prediction, pseudo-labels, retained indices
        and the client weights."""
        t0 = time.perf_counter()
        perf = np.asarray(perf, np.float64); sizes = np.asarray(sizes, np.float64)
        share = perf / perf.sum() if perf.sum() > 0 else np.full(len(perf), 1 / len(perf))
        W = S.alpha * share + S.beta * sizes / sizes.sum()                        # Eq. 4.1
        Phat = W @ P                                                              # Eq. 4.2
        labels = (Phat >= S.tau).astype(np.uint8)                                 # line 20
        Ubar = U.mean(0)                                                          # lines 15-17
        keep = np.sort(np.argsort(Ubar, kind="stable")[: int(round(S.top_k * len(Ubar)))]).astype(np.int32)   # line 21
        self.seconds += time.perf_counter() - t0
        return Phat, labels, keep, W, Ubar

    def distil(self, Xref, Phat, epochs: int):
        """ADAPTATION (not in the original DCFed): train the server's global model on the reference set with the
        aggregated predictions as soft targets."""
        self.seconds += M.train(self.model, Xref, Phat, epochs, self.opt, self.rng)
