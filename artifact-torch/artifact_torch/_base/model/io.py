from typing import TypedDict

import torch


class ModelIO(TypedDict):
    pass


class ModelInput(ModelIO):
    pass


class ModelOutput(ModelIO):
    t_loss: torch.Tensor | None

# Probe of the quality gate.
