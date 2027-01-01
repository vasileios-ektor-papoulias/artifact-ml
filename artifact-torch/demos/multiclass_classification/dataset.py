import pandas as pd
import torch
from artifact_torch.multiclass_classification import ClassSpec
from artifact_torch.nn import Dataset

from demos.multiclass_classification.config import LS_FEATURES
from demos.multiclass_classification.model import MLPInput


class PatientDataset(Dataset[MLPInput]):
    def __init__(self, df: pd.DataFrame, class_spec: ClassSpec):
        ls_targets = [
            class_spec.get_class_idx(class_name=class_name)
            for class_name in df[class_spec.label_name]
        ]
        self._t_features = torch.tensor(df[LS_FEATURES].to_numpy(), dtype=torch.float32)
        self._t_targets = torch.tensor(ls_targets, dtype=torch.long)

    def __len__(self) -> int:
        return len(self._t_targets)

    def __getitem__(self, idx: int) -> MLPInput:
        return MLPInput(t_features=self._t_features[idx], t_targets=self._t_targets[idx])
