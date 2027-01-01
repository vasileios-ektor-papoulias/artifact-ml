from typing import Protocol


class TargetSpecProtocol(Protocol):
    @property
    def target_name(self) -> str: ...

    def __eq__(self, other: object) -> bool: ...
