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
        ls_items = list(mapping.items())
        # The index of a pandas Series can hold a label more than once.
        ls_repeated = [
            identifier
            for identifier, count in Counter(identifier for identifier, _ in ls_items).items()
            if count > 1
        ]
        if ls_repeated:
            raise ValueError(
                f"{len(ls_repeated)} identifier(s) appear more than once: "
                f"{Previewer.preview(items=ls_repeated)}"
            )
        return dict(ls_items)
