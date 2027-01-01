import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Self


class Serializable(ABC):
    @abstractmethod
    def to_dict(self) -> Mapping[str, Any]: ...

    @classmethod
    @abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self: ...

    def serialize(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def deserialize(cls, json_str: str) -> Self:
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON object: {e}") from e
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object.")
        return cls.from_dict(data=data)

    @staticmethod
    def _get_from_data(key: str, data: Mapping[str, Any]) -> Any:
        value = data.get(key)
        if value is None:
            raise KeyError(f"required key: '{key}', got keys: {data.keys()}")
        return value
