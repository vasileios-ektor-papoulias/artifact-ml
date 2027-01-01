from collections.abc import Sequence

import torch
from artifact_torch.nn import DataLoader, Dataset

from tests._support.models import PairInput


class PairDataset(Dataset[PairInput]):
    def __init__(self, features: Sequence[float], targets: Sequence[float]):
        self._features = features
        self._targets = targets

    def __len__(self) -> int:
        return len(self._features)

    def __getitem__(self, idx: int) -> PairInput:
        return PairInput(
            t_features=torch.tensor([self._features[idx]]),
            t_targets=torch.tensor([self._targets[idx]]),
        )


def build_batch(features: Sequence[float], targets: Sequence[float]) -> PairInput:
    return PairInput(
        t_features=torch.tensor(features).reshape(-1, 1),
        t_targets=torch.tensor(targets).reshape(-1, 1),
    )


def build_loader(
    features: Sequence[float] = (1.0, 2.0, 3.0, 4.0),
    targets: Sequence[float] = (2.0, 4.0, 6.0, 8.0),
    batch_size: int = 2,
) -> DataLoader[PairInput]:
    dataset = PairDataset(features=features, targets=targets)
    return DataLoader(dataset, batch_size=batch_size)
