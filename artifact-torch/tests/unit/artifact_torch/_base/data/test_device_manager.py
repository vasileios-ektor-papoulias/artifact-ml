from typing import Any, NamedTuple

import torch
from artifact_torch._base.data.device_manager import DeviceManager

META = torch.device("meta")


class Pair(NamedTuple):
    t_left: torch.Tensor
    t_right: torch.Tensor


def test_move_to_device_valid_with_tensor() -> None:
    assert DeviceManager.move_to_device(data=torch.zeros(1), device=META).device == META


def test_move_to_device_valid_with_nested_data() -> None:
    data: dict[str, Any] = {
        "list": [torch.zeros(1), 1],
        "tuple": (torch.zeros(1), "text"),
        "none": None,
    }
    moved = DeviceManager.move_to_device(data=data, device=META)
    assert moved["list"][0].device == META
    assert moved["list"][1] == 1
    assert isinstance(moved["tuple"], tuple)
    assert moved["tuple"][0].device == META
    assert moved["tuple"][1] == "text"
    assert moved["none"] is None
    assert data["list"][0].device == torch.device("cpu")


def test_move_to_device_valid_with_named_tuple() -> None:
    data = Pair(t_left=torch.zeros(1), t_right=torch.ones(1))
    moved = DeviceManager.move_to_device(data=data, device=META)
    assert isinstance(moved, Pair)
    assert moved.t_left.device == META
    assert moved.t_right.device == META
