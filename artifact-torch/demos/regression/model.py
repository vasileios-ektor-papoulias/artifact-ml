from itertools import pairwise
from typing import Self

import pandas as pd
import torch
from artifact_torch.nn import ModelInput, ModelOutput
from artifact_torch.regression import RegressionParams, Regressor, TargetSpec, TargetStore
from torch import nn


class MLPInput(ModelInput):
    t_features: torch.Tensor
    t_targets: torch.Tensor


class MLPOutput(ModelOutput):
    t_predictions: torch.Tensor


class MLPRegressor(Regressor[MLPInput, MLPOutput, RegressionParams, pd.DataFrame]):
    _t_target_mean: torch.Tensor
    _t_target_std: torch.Tensor

    def __init__(
        self, target_spec: TargetSpec, network: nn.Module, target_mean: float, target_std: float
    ):
        super().__init__()
        self._target_spec = target_spec
        self._network = network
        # Buffers are saved and loaded together with the weights.
        self.register_buffer(name="_t_target_mean", tensor=torch.tensor(target_mean))
        self.register_buffer(name="_t_target_std", tensor=torch.tensor(target_std))
        self._loss = nn.MSELoss()

    @classmethod
    def build(
        cls,
        target_spec: TargetSpec,
        n_features: int,
        ls_hidden_sizes: list[int],
        sr_train_targets: pd.Series,
    ) -> Self:
        ls_layers: list[nn.Module] = []
        for n_inputs, n_outputs in pairwise([n_features, *ls_hidden_sizes]):
            ls_layers += [
                nn.Linear(in_features=n_inputs, out_features=n_outputs),
                nn.BatchNorm1d(num_features=n_outputs),
                nn.LeakyReLU(),
            ]
        ls_layers.append(nn.Linear(in_features=ls_hidden_sizes[-1], out_features=1))
        return cls(
            target_spec=target_spec,
            network=nn.Sequential(*ls_layers),
            target_mean=float(sr_train_targets.mean()),
            target_std=float(sr_train_targets.std()),
        )

    def forward(self, model_input: MLPInput) -> MLPOutput:
        t_predictions = self._compute_predictions(t_features=model_input["t_features"])
        return MLPOutput(
            t_predictions=t_predictions, t_loss=self._loss(t_predictions, model_input["t_targets"])
        )

    @torch.no_grad()
    def predict(self, data: pd.DataFrame, params: RegressionParams) -> TargetStore:
        t_features = torch.tensor(data.to_numpy(), dtype=torch.float32, device=self.device)
        ls_predictions = self._compute_predictions(t_features=t_features).tolist()
        return TargetStore(
            target_spec=self._target_spec, id_to_value=dict(zip(data.index, ls_predictions))
        )

    def _compute_predictions(self, t_features: torch.Tensor) -> torch.Tensor:
        t_outputs = self._network(t_features).squeeze(dim=-1)
        return self._t_target_mean + self._t_target_std * t_outputs
