from collections.abc import Hashable, Mapping
from typing import NamedTuple

from artifact_core._base.typing.artifact_result import Array


class OneVsRestSplit(NamedTuple):
    true: dict[Hashable, bool]
    probs: dict[Hashable, float]


class OneVsRestSplitter:
    @staticmethod
    def split(
        true: Mapping[Hashable, int], probs: Mapping[Hashable, Array], class_idx: int
    ) -> OneVsRestSplit:
        return OneVsRestSplit(
            true={identifier: true_idx == class_idx for identifier, true_idx in true.items()},
            probs={identifier: float(probs[identifier][class_idx]) for identifier in true},
        )

    @classmethod
    def split_and_pool(
        cls, true: Mapping[Hashable, int], probs: Mapping[Hashable, Array], n_classes: int
    ) -> OneVsRestSplit:
        pooled = OneVsRestSplit(true={}, probs={})
        for class_idx in range(n_classes):
            split = cls.split(true=true, probs=probs, class_idx=class_idx)
            for identifier in true:
                pooled.true[identifier, class_idx] = split.true[identifier]
                pooled.probs[identifier, class_idx] = split.probs[identifier]
        return pooled
