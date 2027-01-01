from collections.abc import Hashable, Mapping
from typing import Any, TypeVar

HashableT = TypeVar("HashableT", bound=Hashable)
ValueT = TypeVar("ValueT")


class KeySelector:
    @staticmethod
    def get_non_null_keys(d: Mapping[HashableT, Any]) -> set[HashableT]:
        return {k for k, v in d.items() if v is not None}

    @staticmethod
    def get_common_non_null_keys(*dicts: Mapping[HashableT, Any]) -> set[HashableT]:
        if not dicts:
            return set()
        common = set(dicts[0]).intersection(*dicts[1:])
        return {k for k in common if all(d.get(k) is not None for d in dicts)}

    @staticmethod
    def get_common_keys(*dicts: Mapping[HashableT, Any]) -> set[HashableT]:
        return set(dicts[0]).intersection(*dicts[1:]) if dicts else set()

    @staticmethod
    def restrict_to_keys(
        d: Mapping[HashableT, ValueT],
        keys_from: Mapping[HashableT, Any],
    ) -> dict[HashableT, ValueT]:
        key_set = set(keys_from)
        return {k: v for k, v in d.items() if k in key_set}
