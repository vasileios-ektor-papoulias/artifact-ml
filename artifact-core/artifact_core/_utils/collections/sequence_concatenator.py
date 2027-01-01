from collections.abc import Sequence
from itertools import chain
from typing import TypeVar

T = TypeVar("T")


class SequenceConcatenator:
    @staticmethod
    def concatenate(seq1: Sequence[T], seq2: Sequence[T], /) -> list[T]:
        return list(chain(seq1, seq2))
