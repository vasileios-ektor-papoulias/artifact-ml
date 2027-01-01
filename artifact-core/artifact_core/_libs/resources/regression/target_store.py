import math
from collections.abc import Mapping
from typing import Self, TypeVar

from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resource_specs.regression.spec import TargetSpec
from artifact_core._utils.collections.entity_store import EntityStore, IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class TargetStore(EntityStore[float]):
    def __init__(
        self,
        target_spec: TargetSpecProtocol,
        id_to_value: Mapping[IdentifierT, float] | None = None,
    ):
        super().__init__(initial=None)
        self._target_spec = target_spec
        if id_to_value is not None:
            self.set_multiple(mapping=id_to_value)

    @classmethod
    def build(
        cls, id_to_value: Mapping[IdentifierT, float], target_name: str | None = None
    ) -> Self:
        store = cls(target_spec=TargetSpec(target_name=target_name))
        store.set_multiple(mapping=id_to_value)
        return store

    def __repr__(self) -> str:
        return f"TargetStore(target_name={self.target_name!r}, n_items={self.n_items})"

    @property
    def target_spec(self) -> TargetSpecProtocol:
        return self._target_spec

    @property
    def target_name(self) -> str:
        return self._target_spec.target_name

    @property
    def id_to_value(self) -> Mapping[IdentifierType, float]:
        return self.to_dict

    def set(self, identifier: IdentifierType, value: float) -> None:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Expected a number for {identifier!r}, got {value!r}.") from error
        if not math.isfinite(number):
            raise ValueError(f"Expected a finite number for {identifier!r}, got {value}.")
        super().set(identifier=identifier, value=number)
