import torch
from artifact_torch.nn import Model, ModelInput, ModelOutput
from torch import nn


class PairInput(ModelInput):
    t_features: torch.Tensor
    t_targets: torch.Tensor


class PairOutput(ModelOutput):
    t_out: torch.Tensor


class TwoLayerModel(Model[PairInput, PairOutput]):
    def __init__(self, first_weight: float, second_weight: float):
        super().__init__()
        self.first = nn.Linear(in_features=1, out_features=1, bias=False)
        self.second = nn.Linear(in_features=1, out_features=1, bias=False)
        nn.init.constant_(tensor=self.first.weight, val=first_weight)
        nn.init.constant_(tensor=self.second.weight, val=second_weight)

    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        t_out = self.second(self.first(model_input["t_features"]))
        t_loss = nn.functional.mse_loss(input=t_out, target=model_input["t_targets"])
        return PairOutput(t_loss=t_loss, t_out=t_out)


class LinearModel(Model[PairInput, PairOutput]):
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.linear = nn.Linear(in_features=1, out_features=1, bias=False)
        nn.init.constant_(tensor=self.linear.weight, val=weight)

    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        t_out = self.linear(model_input["t_features"])
        t_loss = nn.functional.mse_loss(input=t_out, target=model_input["t_targets"])
        return PairOutput(t_loss=t_loss, t_out=t_out)

    def backpropagate(self, model_input: PairInput) -> None:
        model_input["t_features"].requires_grad_()
        t_loss = self(model_input)["t_loss"]
        assert t_loss is not None
        t_loss.backward()

    def get_weight(self) -> float:
        return self.linear.weight.item()
