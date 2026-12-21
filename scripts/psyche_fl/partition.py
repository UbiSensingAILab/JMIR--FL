"""Participant-level partition: train / validation / test, the DCFed reference (public) set, and the clients.

Clients are SIMULATED INSTITUTIONS: whole participants are assigned at random to `n_clients` equal-sized groups, so
the clients are statistically similar (IID). No participant appears in more than one of: a client's training data,
the reference set, the validation set, the test set.

The reference set is fixed before any training: `public_frac` of the training participants, drawn at random, with
their outcome labels hidden. The same participants are withheld from FedAvg, so both methods learn from exactly the
same labelled data. Validation participants are also divided among the clients; a client uses its own validation
participants for the client-side performance value that DCFed sends to the server.
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import train_test_split
from config import S


def fixed_split(coh) -> dict:
    """One fixed split for every seed, method and input configuration."""
    by = coh.groupby("pid").y_phq10.max()                # stratify by 'ever PHQ-9 >= 10' (same split for every outcome)
    pids, strata = by.index.to_numpy(), by.to_numpy()
    tr, hold, _, s_hold = train_test_split(pids, strata, train_size=S.train_frac, random_state=S.split_seed, stratify=strata)
    rel = S.val_frac / (1 - S.train_frac)
    va, te = train_test_split(hold, train_size=rel, random_state=S.split_seed + 1, stratify=s_hold)
    s_tr = by.reindex(tr).to_numpy()
    lab, pub = train_test_split(tr, test_size=S.public_frac, random_state=S.split_seed + 2, stratify=s_tr)
    sets = {"train": set(lab), "public": set(pub), "val": set(va), "test": set(te)}
    names = list(sets)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[names[i]] & sets[names[j]], f"overlap {names[i]}/{names[j]}"
    assert set().union(*sets.values()) == set(pids)
    return {k: np.array(sorted(v)) for k, v in sets.items()}


def assign_clients(pids: np.ndarray, seed: int) -> list:
    """Random whole-participant assignment to equal-sized simulated institutions."""
    rng = np.random.default_rng(seed)
    return [np.sort(a) for a in np.array_split(rng.permutation(np.sort(pids)), S.n_clients)]


def rows_of(coh, pids) -> np.ndarray:
    return np.flatnonzero(coh.pid.isin(set(pids)).to_numpy())
