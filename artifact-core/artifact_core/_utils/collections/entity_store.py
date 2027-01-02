from collections.abc import Hashable, ItemsView, Iterable, Iterator, KeysView, Mapping, ValuesView
from typing import (
    Generic,
    TypeVar,
)

from artifact_core._utils.collections.entity_map_reader import EntityMapReader
from artifact_core._utils.collections.previewer import Previewer

IdentifierType = Hashable

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)
StoreDataT = TypeVar("StoreDataT")


class EntityStore(Generic[StoreDataT]):
    def __init__(self, initial: Mapping[IdentifierT, StoreDataT] | None = None):
        self._data: dict[IdentifierType, StoreDataT] = (
            {
                identifier: value
                for identifier, value in EntityMapReader.read(mapping=initial).items()
            }
            if initial is not None
            else {}
        )

    @property
    def keys(self) -> KeysView[IdentifierType]:
        return self._data.keys()

    @property
    def values(self) -> ValuesView[StoreDataT]:
        return self._data.values()

    @property
    def ids(self) -> Iterable[IdentifierType]:
        return list(self.keys)

    @property
    def n_items(self) -> int:
        return len(self._data)

    @property
    def items(self) -> ItemsView[IdentifierType, StoreDataT]:
        return self._data.items()

    @property
    def to_dict(self) -> dict[IdentifierType, StoreDataT]:
        return self._data.copy()

    def __len__(self) -> int:
        return self.n_items

    def __contains__(self, identifier: IdentifierType) -> bool:
        return identifier in self._data

    def __iter__(self) -> Iterator[IdentifierType]:
        return iter(self._data)

    def get(self, identifier: IdentifierType) -> StoreDataT:
        try:
            return self._data[identifier]
        except KeyError:
            raise KeyError(
                f"Unknown identifier: {identifier!r}. Known: {Previewer.preview(items=self._data)}"
            )

    def set(self, identifier: IdentifierType, value: StoreDataT) -> None:
        self._data[identifier] = value

    def set_multiple(self, mapping: Mapping[IdentifierT, StoreDataT]) -> None:
        for identifier, value in EntityMapReader.read(mapping=mapping).items():
            self.set(identifier=identifier, value=value)

    def delete(self, identifier: IdentifierType) -> None:
        try:
            del self._data[identifier]
        except KeyError:
            raise KeyError(
                f"Unknown identifier: {identifier!r}. Known: {Previewer.preview(items=self._data)}"
            )

    def clear(self) -> None:
        self._data.clear()
