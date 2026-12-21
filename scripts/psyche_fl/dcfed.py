"""DCFed: prediction sharing with pseudo-labelling and uncertainty filtering.

Source: S. Montaha, University of Calgary thesis, Chapter 4, Algorithm 1 (printed p. 54) and Eq. 4.1-4.4 (p. 59);
published as Montaha et al., IEEE J Biomed Health Inform 2025, doi 10.1109/JBHI.2025.3622934.

ORIGINAL ALGORITHM, reproduced here line by line:
  line 1      each client trains its own model on its private data for E epochs
  lines 4-8   round 1: train on the private data; later rounds: train on the private data joined with the
              pseudo-labelled reference examples returned by the server
  lines 9-12  the client predicts on the reference (public, unlabelled) set, computes the entropy of each prediction
              and sends predictions, uncertainties, its performance value and its number of training examples
  lines 15-21 the server averages the uncertainties over clients, weights the clients (Eq. 4.1), forms the weighted
              mean prediction (Eq. 4.2), binarises it with threshold tau, and keeps the K% least uncertain examples
  lines 22-24 the retained examples with their pseudo-labels are returned to every client
  OUTPUT      one trained model per client. The original method has NO global model.

ADAPTATIONS needed for tabular depressive symptom prediction (each one is reported as an adaptation):
  A1  Task: one binary outcome per example instead of a segmentation mask, so the image-level uncertainty (Eq. 4.4)
      is the entropy of the single prediction, and intersection over union is computed over examples.
  A2  The performance value is computed on the client's own validation participants (the thesis uses the client's
      held-out test data; test data are never used during training here).
  A3  Model: the same small multilayer perceptron as FedAvg instead of the segmentation network.
  A4  Settings not stated in the thesis, fixed before training: tau = 0.5, K = 50%, the whole private data set is used
      in every round. Learning rate: chosen from the same grid as FedAvg (the thesis value, 1e-5 with cosine decay,
      did not train a tabular model in the earlier reproduction audit). Initial epochs 20, 50 rounds of 2 epochs
      (thesis: 100, 100 rounds of 2), batch 32 (thesis: 8).
  A5  Reference set: 10% of the training participants of PSYCHE-D with labels hidden (the thesis uses a separate
      public data set), sent once to every client.
  A6  Every client starts from the same initial weights as the FedAvg global model (comparable initialisation).
  A8  Early stopping, applied in the same way to every method in this study: the initial local training keeps the
      epoch with the best AUROC on the client's own validation participants, and the reported model of a run is the
      one after the round with the best validation AUROC (the thesis runs a fixed number of epochs and rounds).
  A7  OPTIONAL server model ("DCFed with server model"): the server trains a global model on the reference set with
      the aggregated predictions as soft targets. Clients send and receive nothing extra. This is not part of the
      original algorithm and is always reported under its own name.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score
from config import S
import model as M
from comms import Monitor
from server import Server, entropy, iou


def run(clients, ctx, lr: float, seed: int, setup_bytes, evaluate, audit_labels=None):
    """Returns per-round history, the final client models, the server model (adaptation A7), comms and audits.
    audit_labels: hidden labels of the reference set, used ONLY to describe pseudo-label quality afterwards."""
    n_in, Xref_raw = ctx["n_in"], ctx["Xref_raw"]
    server = Server(n_in, seed, lr)
    Xref_server = np.nan_to_num((Xref_raw - ctx["mean"]) / ctx["sd"])
    mon = Monitor(len(clients))
    for c, (up, down) in zip(clients, setup_bytes):
        mon.rows.append((0, c.cid, "up", "scaling statistics", up)); mon.rows.append((0, c.cid, "down", "scaling statistics", down))
    for c in clients:                                                     # one-off: reference set to every client (A5)
        msg = mon.send(0, c.cid, "down", "reference set features", Xref_raw.astype(np.float32))
        c.receive_reference(np.frombuffer(msg, dtype=np.float32).reshape(Xref_raw.shape))
        c.new_model(n_in, seed, lr); c.train_seconds = 0.0                # A6
        c.fit_early(S.dcfed_initial_epochs)                               # line 1, with early stopping (A8)
    n_ref = len(Xref_raw); pseudo = None; history = []; audits = []
    for t in range(1, S.rounds + 1):                                      # line 2
        P, U, perf, sizes = [], [], [], []
        for c in clients:                                                 # lines 3-13
            extra = None
            if t > 1 and pseudo is not None:
                keep, lab = pseudo
                extra = (c.Xref[keep], lab.astype(np.float64))            # line 7
            c.fit(S.epochs_per_round, extra=extra)
            p = M.predict(c.model, c.Xref)                                # line 9
            u = entropy(p)                                                # lines 10-11
            v = iou(c.yval, M.predict(c.model, c.Xval))                   # A2
            msg = mon.send(t, c.cid, "up", "predictions, uncertainties, performance, size",
                           p.astype(np.float32), u.astype(np.float32), np.float32(v), np.int32(len(c.y)))   # line 12
            buf = np.frombuffer(msg[: 8 * n_ref], dtype=np.float32)
            P.append(buf[:n_ref].astype(np.float64)); U.append(buf[n_ref:].astype(np.float64)); perf.append(v); sizes.append(len(c.y))
        P, U = np.array(P), np.array(U)
        Phat, labels, keep, W, Ubar = server.aggregate_predictions(P, U, perf, sizes)
        for c in clients:                                                 # lines 22-24
            mon.send(t, c.cid, "down", "retained indices and pseudo-labels", keep, labels[keep])
        pseudo = (keep, labels[keep])
        server.distil(Xref_server, Phat, S.epochs_per_round)             # A7 (no client communication)
        a = {"round": t, "n_retained": int(len(keep)), "share_positive_retained": float(labels[keep].mean()),
             "share_positive_all": float(labels.mean()), "mean_aggregated_risk": float(Phat.mean()),
             "mean_uncertainty_retained": float(Ubar[keep].mean()),
             "mean_uncertainty_dropped": float(np.delete(Ubar, keep).mean()),
             "client_weights": W.tolist(), "client_iou": [float(x) for x in perf],
             "client_disagreement_sd": float(P.std(0).mean())}
        if audit_labels is not None:
            yk = audit_labels[keep]; lk = labels[keep]
            a.update({"true_prevalence_reference": float(audit_labels.mean()), "true_prevalence_retained": float(yk.mean()),
                      "true_prevalence_dropped": float(np.delete(audit_labels, keep).mean()),
                      "pseudo_label_accuracy_retained": float((lk == yk).mean()),
                      "pseudo_label_sensitivity_retained": float(((lk == 1) & (yk == 1)).sum() / max(yk.sum(), 1)),
                      "pseudo_label_ppv_retained": float(((lk == 1) & (yk == 1)).sum() / lk.sum()) if lk.sum() else None,
                      "aggregated_auroc_reference": float(roc_auc_score(audit_labels, Phat))})
        audits.append(a)
        per_client = [evaluate(lambda X, c=c: M.predict(c.model, X), f"dcfed_c{c.cid}") for c in clients]
        row = {"round": t, **{k: float(np.mean([pc[k] for pc in per_client])) for k in per_client[0]}}
        row.update({f"server_{k}": v for k, v in evaluate(lambda X: M.predict(server.model, X), "dcfed_server").items()})
        history.append(row)
    timing = {"local_training_seconds": float(sum(c.train_seconds for c in clients)), "server_seconds": float(server.seconds)}
    return {"history": history, "client_models": [c.model for c in clients], "server_model": server.model,
            "comms": mon.summary(S.rounds), "timing": timing, "audits": audits, "n_reference": n_ref}
