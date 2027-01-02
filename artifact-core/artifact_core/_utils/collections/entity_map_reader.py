from collections import Counter
from collections.abc import Hashable, Mapping
from typing import TypeVar

from artifact_core._utils.collections.previewer import Previewer

IdentifierT = TypeVar("IdentifierT", bound=Hashable)
ValueT = TypeVar("ValueT")


class EntityMapReader:
    @staticmethod
    def read(mapping: Mapping[IdentifierT, ValueT]) -> dict[IdentifierT, ValueT]:
        if not hasattr(mapping, "items"):
            raise TypeError(
                "Expected a mapping from identifiers to values, for example a dict, "
                f"got {type(mapping).__name__}."
            )
        items = list(mapping.items())
        # The index of a pandas Series can hold a label more than once.
        repeated = [
            identifier
            for identifier, count in Counter(identifier for identifier, _ in items).items()
            if count > 1
        ]
        if repeated:
            raise ValueError(
                f"{len(repeated)} identifier(s) appear more than once: "
                f"{Previewer.preview(repeated)}"
            )
        return dict(items)
