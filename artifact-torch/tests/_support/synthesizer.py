import pandas as pd
import torch
from artifact_torch.table_comparison import GenerationParams, TableSynthesizer
from torch import nn

from tests._support.models import PairInput, PairOutput


class RowCount(GenerationParams):
    n_rows: int


class ConstantSynthesizer(TableSynthesizer[PairInput, PairOutput, RowCount]):
    def __init__(self, constant: float = 0.0):
        super().__init__()
        self._constant = nn.Parameter(torch.tensor([constant]))

    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        t_out = self._constant.expand_as(model_input["t_targets"])
        t_loss = nn.functional.mse_loss(input=t_out, target=model_input["t_targets"])
        return PairOutput(t_loss=t_loss, t_out=t_out)

    def generate(self, params: RowCount) -> pd.DataFrame:
        constant = self._constant.item()
        return pd.DataFrame({"value": [constant + idx for idx in range(params["n_rows"])]})
