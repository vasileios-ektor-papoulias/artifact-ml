import torch

from tests._support.models import LinearModel


def test_params_valid() -> None:
    assert LinearModel(weight=2.0).params == {"linear.weight": torch.tensor([[2.0]])}


def test_param_count_valid() -> None:
    model = LinearModel()
    assert model.param_count == {
        "total_parameters": 1,
        "trainable_parameters": 1,
        "non_trainable_parameters": 0,
    }
    model.linear.weight.requires_grad = False
    assert model.param_count == {
        "total_parameters": 1,
        "trainable_parameters": 0,
        "non_trainable_parameters": 1,
    }


def test_device_valid() -> None:
    model = LinearModel()
    assert model.device == torch.device("cpu")
    model.device = torch.device("meta")
    assert model.device == torch.device("meta")
    assert model.linear.weight.device == torch.device("meta")


def test_load_params_valid() -> None:
    model = LinearModel(weight=1.0)
    model.load_params(params=LinearModel(weight=3.0).params)
    assert model.get_weight() == 3.0
