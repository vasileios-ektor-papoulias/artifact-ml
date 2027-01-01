from collections.abc import Mapping
from typing import Any, Self, TypedDict

from artifact_core._interfaces.serializable import Serializable
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol


class TargetSpecData(TypedDict):
    target_name: str


class TargetSpec(Serializable, TargetSpecProtocol):
    _default_target_name = "target"
    _target_name_key = "target_name"

    def __init__(self, target_name: str | None = None):
        self._target_name = target_name if target_name is not None else self._default_target_name

    @property
    def target_name(self) -> str:
        return self._target_name

    def __repr__(self) -> str:
        return f"TargetSpec(target_name={self._target_name!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TargetSpec):
            return NotImplemented
        return self._target_name == other._target_name

    def to_dict(self) -> TargetSpecData:
        return TargetSpecData(target_name=self._target_name)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(target_name=cls._get_from_data(key=cls._target_name_key, data=data))
