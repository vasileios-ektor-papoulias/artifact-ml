from typing import Any

import torch
from artifact_torch._base.data.device_manager import DeviceManager

META = torch.device("meta")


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
