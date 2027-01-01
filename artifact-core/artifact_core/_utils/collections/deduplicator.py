import warnings
from collections.abc import Hashable, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)


class Deduplicator:
    @staticmethod
    def deduplicate(seq: Sequence[T], warn: bool = True) -> list[T]:
        seen: set[T] = set()
        out: list[T] = []
        dups: list[T] = []
        for x in seq:
            if x in seen:
                if x not in dups:
                    dups.append(x)
            else:
                seen.add(x)
                out.append(x)
        if warn and dups:
            warnings.warn(f"Input contained duplicates (removed): {dups}")
        return out

    @staticmethod
    def to_set(seq: Sequence[T], warn: bool = True) -> set[T]:
        return set(Deduplicator.deduplicate(seq=seq, warn=warn))
