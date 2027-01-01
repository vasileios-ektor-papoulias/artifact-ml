import pandas as pd
import torch
from artifact_torch.nn import Dataset

from demos.regression.config import LS_FEATURES, TARGET
from demos.regression.model import MLPInput


class PatientDataset(Dataset[MLPInput]):
    def __init__(self, df: pd.DataFrame):
        self._t_features = torch.tensor(df[LS_FEATURES].to_numpy(), dtype=torch.float32)
        self._t_targets = torch.tensor(df[TARGET].to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self._t_targets)

    def __getitem__(self, idx: int) -> MLPInput:
        return MLPInput(t_features=self._t_features[idx], t_targets=self._t_targets[idx])
