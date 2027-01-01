from collections.abc import Hashable
from itertools import pairwise
from typing import Self

import pandas as pd
import torch
from artifact_core.typing import ClassDistribution
from artifact_torch.multiclass_classification import (
    ClassificationParams,
    ClassSpec,
    MulticlassClassificationResults,
    MulticlassClassifier,
)
from artifact_torch.nn import ModelInput, ModelOutput
from torch import nn


class MLPInput(ModelInput):
    t_features: torch.Tensor
    t_targets: torch.Tensor


class MLPOutput(ModelOutput):
    t_logits: torch.Tensor


class MLPClassifier(MulticlassClassifier[MLPInput, MLPOutput, ClassificationParams, pd.DataFrame]):
    def __init__(self, class_spec: ClassSpec, network: nn.Module):
        super().__init__()
        self._class_spec = class_spec
        self._network = network
        self._loss = nn.CrossEntropyLoss()

    @classmethod
    def build(cls, class_spec: ClassSpec, n_features: int, ls_hidden_sizes: list[int]) -> Self:
        ls_layers: list[nn.Module] = []
        for n_inputs, n_outputs in pairwise([n_features, *ls_hidden_sizes]):
            ls_layers += [
                nn.Linear(in_features=n_inputs, out_features=n_outputs),
                nn.BatchNorm1d(num_features=n_outputs),
                nn.LeakyReLU(),
            ]
        ls_layers.append(
            nn.Linear(in_features=ls_hidden_sizes[-1], out_features=class_spec.n_classes)
        )
        return cls(class_spec=class_spec, network=nn.Sequential(*ls_layers))

    def forward(self, model_input: MLPInput) -> MLPOutput:
        t_logits = self._network(model_input["t_features"])
        return MLPOutput(t_logits=t_logits, t_loss=self._loss(t_logits, model_input["t_targets"]))

    @torch.no_grad()
    def classify(
        self, data: pd.DataFrame, params: ClassificationParams
    ) -> MulticlassClassificationResults:
        t_features = torch.tensor(data.to_numpy(), dtype=torch.float32, device=self.device)
        t_probs = torch.softmax(self._network(t_features), dim=-1).cpu()
        id_to_probs: dict[Hashable, ClassDistribution] = dict(zip(data.index, t_probs.numpy()))
        id_to_class: dict[Hashable, str] = {
            identifier: self._class_spec.class_names[int(class_idx)]
            for identifier, class_idx in zip(data.index, t_probs.argmax(dim=-1).tolist())
        }
        return MulticlassClassificationResults.from_spec(
            class_spec=self._class_spec, id_to_class=id_to_class, id_to_probs=id_to_probs
        )
