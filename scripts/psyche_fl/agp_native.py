"""Native AutoGluon NN_TORCH client with one fixed input schema for all clients (AutoGluon environment).

Protocol: results/psyche_fl/autogluon_primary/PROTOCOL.md, section "Handling of binary and other low-cardinality inputs".

`SchemaClient` is the client of the pilot (`ag_fed_native.NativeClient`: the unmodified
`TabularNeuralNetTorchModel` with its own network, preprocessing objects, optimizer builder, training loop and
prediction method) with one change in how the model object is constructed: AutoGluon's public `fit`
(num_epochs = 0) is called on a fixed synthetic construction table and not on the client's own data, so that the
type AutoGluon assigns to every input (continuous; no one-hot coding, no dropped input) cannot differ between
clients. The federated mean and SD are then written into the model's own imputer and scaler, as in the pilot.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from ag_fed_native import HP, NativeClient, TabularNeuralNetTorchModel, sha

N_CONSTRUCTION = 64


def construction_table(names: list):
    """Seeded random numbers (many distinct values in every column, no missing value) and alternating labels.
    The same table for every client, method, seed and learning rate; it contains no participant data."""
    rng = np.random.default_rng(20261210)
    return pd.DataFrame(rng.normal(size=(N_CONSTRUCTION, len(names))), columns=names), pd.Series(np.arange(N_CONSTRUCTION) % 2)


class SchemaClient(NativeClient):
    def build(self, mean, sd, lr: float):
        Xc, yc = construction_table(self.names)
        m = TabularNeuralNetTorchModel(path=self.path, name=f"NeuralNetTorch_client{self.cid + 1}", problem_type="binary",
                                       eval_metric="roc_auc", hyperparameters=dict(HP, seed_value=self.seed))
        m.fit(X=Xc, y=yc, num_cpus=1, num_gpus=0, verbosity=0)
        t = m._types_of_features
        assert t["continuous"] == self.names and not any(t[k] for k in t if k != "continuous") and not m.features_to_drop
        assert [x[0] for x in m.processor.transformers_] == ["continuous"] and list(m.processor.transformers_[0][2]) == self.names
        pipe = m.processor.named_transformers_["continuous"]; imp, sc = pipe.named_steps["imputer"], pipe.named_steps["scaler"]
        assert imp.statistics_.shape == mean.shape == sc.mean_.shape
        imp.statistics_ = mean.copy(); sc.mean_ = mean.copy(); sc.scale_ = sd.copy(); sc.var_ = sd ** 2      # federated statistics
        _, self.opt_kwargs, _, self.loss_kwargs, _ = m._prepare_params(m._get_model_params())
        self.opt_kwargs = dict(self.opt_kwargs, learning_rate=float(lr))                                      # the one tuned setting
        self.model = m
        self.ds = m._generate_dataset(X=self.X, y=pd.Series(self.y))
        self.ds_own = m._generate_dataset(X=self.X_own, y=pd.Series(self.y_own))
        self.new_optimizer()

    def transformed(self, X: pd.DataFrame) -> np.ndarray:
        """Inputs as the network receives them (the model's own preprocessing)."""
        return np.asarray(self.model.processor.transform(self.model.preprocess(X)), np.float64)

    def describe(self, probe: pd.DataFrame) -> dict:
        m = self.model
        return {"class": f"{type(m).__module__}.{type(m).__name__}", "network": f"{type(m.model).__module__}.{type(m.model).__name__}",
                "input_order_sha": sha([np.array("|".join(m.processor.transformers_[0][2]).encode())]),
                "types": {k: len(v) for k, v in m._types_of_features.items()},
                "architecture": json.loads(json.dumps(m.model.architecture_desc, default=str)),
                "shapes": [list(v.shape) for v in m.model.state_dict().values()],
                "preprocessing_sha": sha([self.transformed(probe)])}
