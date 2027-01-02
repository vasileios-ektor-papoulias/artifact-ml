from enum import Enum
from typing import TypeVar

EnumT = TypeVar("EnumT", bound=Enum)


class EnumResolver:
    @staticmethod
    def resolve(value: EnumT | str, enum_class: type[EnumT]) -> EnumT:
        if isinstance(value, enum_class):
            return value
        members = enum_class.__members__
        if isinstance(value, str) and value in members:
            return members[value]
        raise ValueError(
            f"Unknown {enum_class.__name__}: {value!r}. Known names: {', '.join(members)}."
        )
