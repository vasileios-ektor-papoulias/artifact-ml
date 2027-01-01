from collections.abc import Hashable, Mapping
from dataclasses import dataclass

from artifact_core._base.typing.artifact_result import Array


@dataclass(frozen=True)
class OneVsRestSplit:
    true: Mapping[Hashable, bool]
    probs: Mapping[Hashable, float]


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
        pooled_true: dict[Hashable, bool] = {}
        pooled_probs: dict[Hashable, float] = {}
        for class_idx in range(n_classes):
            split = cls.split(true=true, probs=probs, class_idx=class_idx)
            for identifier in true:
                pooled_true[identifier, class_idx] = split.true[identifier]
                pooled_probs[identifier, class_idx] = split.probs[identifier]
        return OneVsRestSplit(true=pooled_true, probs=pooled_probs)
