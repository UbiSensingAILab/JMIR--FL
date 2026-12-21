"""FedAvg (McMahan et al. 2017): weight sharing with sample-weighted averaging, all clients in every round."""
from __future__ import annotations
import numpy as np
from config import S
import model as M
from comms import Monitor
from server import Server


def _decode(msg: bytes, like: list) -> list:
    flat = np.frombuffer(msg, dtype=np.float32, count=sum(w.size for w in like)); out, i = [], 0
    for w in like:
        out.append(flat[i:i + w.size].reshape(w.shape).copy()); i += w.size
    return out


def run(clients, ctx, lr: float, seed: int, setup_bytes, evaluate):
    """ctx: dict with n_in. evaluate(predict_fn) -> dict of per-round metrics. Returns history, final model, comms."""
    n_in = ctx["n_in"]
    server = Server(n_in, seed, lr)
    mon = Monitor(len(clients))
    for c, (up, down) in zip(clients, setup_bytes):                      # one-off: scaling statistics
        mon.rows.append((0, c.cid, "up", "scaling statistics", up)); mon.rows.append((0, c.cid, "down", "scaling statistics", down))
    for c in clients:
        c.new_model(n_in, seed, lr); c.train_seconds = 0.0
    history = []
    for r in range(1, S.rounds + 1):
        gw = M.get_weights(server.model)
        received, sizes = [], []
        for c in clients:
            msg = mon.send(r, c.cid, "down", "global model weights", *gw)                 # server -> client
            M.set_weights(c.model, _decode(msg, gw))
            c.fit(S.epochs_per_round, fresh_lr=lr)                                        # local training on private data
            lw = M.get_weights(c.model)
            msg = mon.send(r, c.cid, "up", "local model weights", *lw, np.int32(len(c.y)))   # client -> server
            received.append(_decode(msg, gw)); sizes.append(len(c.y))
        server.aggregate_weights(received, sizes)
        history.append({"round": r, **evaluate(lambda X: M.predict(server.model, X), "fedavg")})
    for c in clients:                                                    # final global model is redistributed
        mon.send(S.rounds, c.cid, "down", "final global model weights", *M.get_weights(server.model))
    timing = {"local_training_seconds": float(sum(c.train_seconds for c in clients)), "server_seconds": float(server.seconds)}
    return {"history": history, "model": server.model, "comms": mon.summary(S.rounds), "timing": timing,
            "n_parameters": M.n_parameters(server.model)}
