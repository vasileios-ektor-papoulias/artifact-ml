from typing import Any, overload

import torch

from artifact_torch._base.model.io import ModelIO


class DeviceManager:
    @classmethod
    @overload
    def move_to_device(cls, data: ModelIO, device: torch.device) -> ModelIO: ...

    @classmethod
    @overload
    def move_to_device(cls, data: dict[str, Any], device: torch.device) -> dict[str, Any]: ...

    @classmethod
    @overload
    def move_to_device(cls, data: list[Any], device: torch.device) -> list[Any]: ...

    @classmethod
    @overload
    def move_to_device(cls, data: tuple[Any, ...], device: torch.device) -> tuple[Any, ...]: ...

    @classmethod
    @overload
    def move_to_device(cls, data: torch.Tensor, device: torch.device) -> torch.Tensor: ...

    @classmethod
    @overload
    def move_to_device(cls, data: Any, device: torch.device) -> Any: ...

    @classmethod
    def move_to_device(cls, data: Any, device: torch.device) -> Any:
        if isinstance(data, dict):
            return {k: cls.move_to_device(data=v, device=device) for k, v in data.items()}
        elif isinstance(data, list):
            return [cls.move_to_device(data=item, device=device) for item in data]
        elif isinstance(data, tuple):
            items = [cls.move_to_device(data=item, device=device) for item in data]
            is_named_tuple = hasattr(data, "_fields")
            return type(data)(*items) if is_named_tuple else tuple(items)
        elif isinstance(data, torch.Tensor):
            return data.to(device)
        else:
            return data
