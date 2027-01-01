from dataclasses import dataclass

import torch
from artifact_torch.binary_classification import ClassificationParams
from artifact_torch.nn import ModelInput, ModelOutput


class MLPClassifierInput(ModelInput):
    t_features: torch.Tensor
    t_targets: torch.Tensor


class MLPClassifierOutput(ModelOutput):
    t_logits: torch.Tensor
    t_loss: torch.Tensor | None


@dataclass
class MLPClassificationParams(ClassificationParams):
    threshold: float
