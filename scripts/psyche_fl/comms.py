"""Communication monitoring. Every message is actually serialised and its length in bytes is recorded.

Serialisation (stated assumption): arrays are sent as raw little-endian buffers with the data type named below,
without compression and without transport overhead (headers, TLS). Sizes therefore are payload bytes.
  model weights                 float32 per parameter
  number of training examples   int32
  predictions, uncertainties    float32 per reference example
  client performance value      float32
  retained reference indices    int32 per retained example
  pseudo-labels                 uint8 per retained example (hard labels)
  reference set features        float32 per value (one-off, DCFed only)
  scaling statistics            float64 per value (one-off, both methods)
"""
from __future__ import annotations
import numpy as np


def payload(*arrays) -> bytes:
    """Serialise the arrays of one message."""
    return b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)


class Monitor:
    """Records uploaded (client -> server) and downloaded (server -> client) bytes per round and per client."""

    def __init__(self, n_clients: int):
        self.n = n_clients
        self.rows = []                                   # (round, client, direction, what, bytes)

    def send(self, rnd: int, client: int, direction: str, what: str, *arrays) -> bytes:
        msg = payload(*arrays)
        self.rows.append((rnd, client, direction, what, len(msg)))
        return msg

    def per_round(self, n_rounds: int) -> dict:
        up = np.zeros(n_rounds + 1); down = np.zeros(n_rounds + 1)       # index 0 = one-off set-up
        for rnd, _, direction, _, b in self.rows:
            (up if direction == "up" else down)[rnd] += b
        return {"up": up.tolist(), "down": down.tolist(), "total": (up + down).tolist(),
                "cumulative": np.cumsum(up + down).tolist()}

    def summary(self, n_rounds: int) -> dict:
        pr = self.per_round(n_rounds)
        by_what = {}
        for _, _, direction, what, b in self.rows:
            by_what[f"{direction}:{what}"] = by_what.get(f"{direction}:{what}", 0) + b
        return {"uploaded_bytes": float(sum(pr["up"])), "downloaded_bytes": float(sum(pr["down"])),
                "total_bytes": float(sum(pr["total"])), "setup_bytes": float(pr["total"][0]),
                "bytes_per_round_mean": float(np.mean(pr["total"][1:])), "by_message": by_what, "per_round": pr}
