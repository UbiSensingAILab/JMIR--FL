"""A federated client whose local model is the native AutoGluon NN_TORCH model (AutoGluon environment).

Protocol: results/psyche_fl/followups/autogluon_federated/PROTOCOL.md.

The local model is `TabularNeuralNetTorchModel` (registered in AutoGluon under the key NN_TORCH) with its own
network (`EmbedNet`), preprocessing objects, optimizer builder, training loop and prediction method. Nothing of the
model is replaced or modified, and no network is defined in this file.

What this file adds around the model:
  build()        public `fit` with num_epochs = 0 (builds preprocessing, network, optimizer), then the federated
                 mean and standard deviation are written into the model's own imputer and scaler
  get/set        weights are read and written through the state_dict of the model's network
  train()        the model's own training loop `_train_net` on a data set made by its own `_generate_dataset`
                 (internal methods of AutoGluon 1.6.3; the public `fit` rebuilds the network and cannot continue)
  predict()      public `predict_proba`
"""
from __future__ import annotations
import copy, hashlib, json
import numpy as np
import pandas as pd
import torch
from autogluon.tabular.models.tabular_nn.torch.tabular_nn_torch import TabularNeuralNetTorchModel
from autogluon.tabular.models.tabular_nn.torch.torch_network_modules import EmbedNet
from autogluon.tabular.registry import ag_model_registry

assert ag_model_registry.key_to_cls("NN_TORCH") is TabularNeuralNetTorchModel      # the class AutoGluon itself uses for NN_TORCH

# AutoGluon's default NN_TORCH hyperparameters, written out, with the two preprocessing settings of the protocol.
HP = {"num_layers": 4, "hidden_size": 128, "activation": "relu", "dropout_prob": 0.1, "use_batchnorm": False,
      "optimizer": "adam", "learning_rate": 0.0003, "weight_decay": 0.000001, "batch_size": 32,
      "proc.impute_strategy": "mean", "proc.skew_threshold": 1e30,                  # one preprocessing for all clients
      "num_epochs": 0,                                                               # `fit` only builds the model
      "ag_args_fit": {"drop_unique": False}}                                         # no client drops an input on its own


def sha(arrays) -> str:
    return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()[:16]


def initial_weights(architecture: dict, seed: int) -> list:
    """Weights of a new AutoGluon network (EmbedNet) built from the agreed architecture description with a seed."""
    torch.manual_seed(seed)
    net = EmbedNet(problem_type="binary", num_net_outputs=2, architecture_desc=copy.deepcopy(architecture))
    return [v.detach().numpy().astype(np.float32).copy() for v in net.state_dict().values()]


class NativeClient:
    def __init__(self, cid: int, X, y, X_own, y_own, names: list, path: str, seed: int):
        self.cid, self.names, self.path, self.seed = cid, names, path, seed
        self.X_raw, self.y = np.asarray(X, float), np.asarray(y).astype(np.int64)
        self.X, self.X_own, self.y_own = self.frame(X), self.frame(X_own), np.asarray(y_own).astype(np.int64)
        self.X_ref = None
        self.model = None                      # TabularNeuralNetTorchModel
        self.log = []                          # one row per local training call

    def frame(self, X) -> pd.DataFrame:
        return pd.DataFrame(np.asarray(X, float), columns=self.names)

    # ---- preprocessing statistics (no row leaves the client; rule of server.Client.statistics) -------------------
    def statistics(self):
        ok = ~np.isnan(self.X_raw); z = np.where(ok, self.X_raw, 0.0)
        return ok.sum(0).astype(np.float64), z.sum(0), (z ** 2).sum(0)

    # ---- native model ---------------------------------------------------------------------------------------------
    def build(self, mean, sd):
        m = TabularNeuralNetTorchModel(path=self.path, name=f"NeuralNetTorch_client{self.cid + 1}", problem_type="binary",
                                       eval_metric="roc_auc", hyperparameters=dict(HP, seed_value=self.seed))
        m.fit(X=self.X, y=pd.Series(self.y), num_cpus=1, num_gpus=0, verbosity=0)
        t = m._types_of_features
        assert t["continuous"] == self.names and not any(t[k] for k in t if k != "continuous") and not m.features_to_drop, \
            f"client {self.cid}: inputs are not all treated as continuous: { {k: len(v) for k, v in t.items()} }"
        assert [x[0] for x in m.processor.transformers_] == ["continuous"]
        pipe = m.processor.named_transformers_["continuous"]; imp, sc = pipe.named_steps["imputer"], pipe.named_steps["scaler"]
        assert imp.statistics_.shape == mean.shape == sc.mean_.shape
        imp.statistics_ = mean.copy(); sc.mean_ = mean.copy(); sc.scale_ = sd.copy(); sc.var_ = sd ** 2   # federated statistics
        _, self.opt_kwargs, _, self.loss_kwargs, _ = m._prepare_params(m._get_model_params())
        self.model = m
        self.ds = m._generate_dataset(X=self.X, y=pd.Series(self.y))             # made after the statistics were set
        self.ds_own = m._generate_dataset(X=self.X_own, y=pd.Series(self.y_own))
        self.new_optimizer()

    def describe(self, probe: pd.DataFrame) -> dict:
        """What the compatibility check compares: input types, architecture, and the transformed synthetic table."""
        m = self.model
        return {"class": type(m).__name__, "network": type(m.model).__name__,
                "types": {k: len(v) for k, v in m._types_of_features.items()},
                "architecture": json.loads(json.dumps(m.model.architecture_desc, default=str)),
                "shapes": [list(v.shape) for v in m.model.state_dict().values()],
                "preprocessing_sha": sha([np.asarray(m.processor.transform(m.preprocess(probe)), np.float64)])}

    def get_weights(self) -> list:
        return [v.detach().cpu().numpy().astype(np.float32).copy() for v in self.model.model.state_dict().values()]

    def set_weights(self, weights: list):
        sd = self.model.model.state_dict()
        self.model.model.load_state_dict({k: torch.from_numpy(np.asarray(w)).to(v.dtype) for (k, v), w in zip(sd.items(), weights)})

    def new_optimizer(self, **override):
        self.model.optimizer = self.model._init_optimizer(**{**self.opt_kwargs, **override})

    def receive_reference(self, X_ref):
        self.X_ref = self.frame(X_ref)

    def train(self, epochs: int, rnd: int, extra=None, own_validation: bool = False) -> dict:
        """Native training loop from the current weights. extra = (reference rows, pseudo-labels) joined to the
        fitting data. own_validation: native validation step, the best epoch on the client's own validation data is kept."""
        m = self.model; ds = self.ds; row = {"round": rnd, "client": self.cid, "rows_fitting": int(len(self.y)), "rows_pseudo": 0}
        if extra is not None and len(extra[1]):
            Xe, ye = extra
            ds = m._generate_dataset(X=pd.concat([self.X, Xe], ignore_index=True), y=pd.Series(np.concatenate([self.y, ye]).astype(np.int64)))
            tail = np.asarray(ds.get_labels()).reshape(-1)[len(self.y):]
            row.update(rows_pseudo=int(len(ye)), pseudo_labels_in_training_data=bool(np.array_equal(tail.astype(np.int64), np.asarray(ye).astype(np.int64))),
                       pseudo_positive=int(np.sum(ye)))
        before = sha(self.get_weights())
        torch.manual_seed(self.seed * 100000 + rnd * 100 + self.cid)               # batch order and dropout
        m._train_net(train_dataset=ds, loss_kwargs=dict(self.loss_kwargs), batch_size=HP["batch_size"], num_epochs=epochs,
                     epochs_wo_improve=None, val_dataset=self.ds_own if own_validation else None, verbosity=0)
        row.update(rows_trained=int(len(ds)), epochs=int(epochs), epoch_kept=int(m.params_trained["num_epochs"]) if own_validation else int(epochs),
                   weights_before=before, weights_after=sha(self.get_weights()))
        self.log.append(row)
        return row

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X), np.float64)
