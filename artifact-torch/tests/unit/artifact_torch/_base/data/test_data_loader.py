import torch

from tests._support.data import build_loader


def test_iter_valid() -> None:
    loader = build_loader(features=[1.0, 2.0, 3.0], targets=[2.0, 4.0, 6.0], batch_size=2)
    batches = [
        (batch["t_features"].flatten().tolist(), batch["t_targets"].flatten().tolist())
        for batch in loader
    ]
    assert batches == [([1.0, 2.0], [2.0, 4.0]), ([3.0], [6.0])]


def test_iter_valid_moves_batches_to_device() -> None:
    loader = build_loader()
    assert loader.device == torch.device("cpu")
    loader.device = torch.device("meta")
    assert loader.device == torch.device("meta")
    assert {batch["t_features"].device.type for batch in loader} == {"meta"}
