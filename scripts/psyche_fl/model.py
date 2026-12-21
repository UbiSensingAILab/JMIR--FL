"""Model architecture (replaceable) and local training. Every client and the server use the same architecture."""
from __future__ import annotations
import time
import numpy as np
import torch
from torch import nn
from config import S

torch.set_num_threads(1)
REGISTRY = {}


def register(name):
    def deco(fn):
        REGISTRY[name] = fn; return fn
    return deco


@register("mlp")
def mlp(n_in: int) -> nn.Module:
    layers, prev = [], n_in
    for h in S.hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]; prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def build_model(n_in: int, seed: int) -> nn.Module:
    """New model with a reproducible initialisation. Add architectures with @register and set Settings.model."""
    torch.manual_seed(seed)
    return REGISTRY[S.model](n_in)


def get_weights(model) -> list:
    return [p.detach().cpu().numpy().astype(np.float32).copy() for p in model.state_dict().values()]


def set_weights(model, weights) -> None:
    sd = model.state_dict()
    model.load_state_dict({k: torch.from_numpy(np.asarray(w)).to(v.dtype) for (k, v), w in zip(sd.items(), weights)})


def n_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def predict(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X).float()).squeeze(1)).numpy().astype(np.float64)


def make_optimizer(model, lr: float):
    return torch.optim.Adam(model.parameters(), lr=lr)


def train(model, X: np.ndarray, y: np.ndarray, epochs: int, opt, rng: np.random.Generator) -> float:
    """Local training with binary cross-entropy (targets may be hard 0/1 labels or soft probabilities).
    Returns the wall-clock training time in seconds."""
    t0 = time.perf_counter()
    model.train()
    Xt, yt = torch.from_numpy(X).float(), torch.from_numpy(y).float()
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(y)))
        for i in range(0, len(y), S.batch):
            b = order[i:i + S.batch]
            opt.zero_grad()
            loss_fn(model(Xt[b]).squeeze(1), yt[b]).backward()
            opt.step()
    return time.perf_counter() - t0
