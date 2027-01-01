from collections.abc import Hashable, Mapping, Sequence

import numpy as np

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.splitter import (
    OneVsRestSplitter,
)
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_curves import (
    ROCPRCurveCalculator,
)


class OneVsRestCurveCalculator:
    @staticmethod
    def compute_roc_curves(
        true: Mapping[Hashable, int], probs: Mapping[Hashable, Array], class_names: Sequence[str]
    ) -> dict[str, Array]:
        class_to_array: dict[str, Array] = {}
        for class_idx, class_name in enumerate(class_names):
            split = OneVsRestSplitter.split(true=true, probs=probs, class_idx=class_idx)
            class_to_array[class_name] = ROCPRCurveCalculator.compute_roc(
                true=split.true, probs=split.probs
            )
        return class_to_array

    @staticmethod
    def compute_pr_curves(
        true: Mapping[Hashable, int], probs: Mapping[Hashable, Array], class_names: Sequence[str]
    ) -> dict[str, Array]:
        class_to_array: dict[str, Array] = {}
        for class_idx, class_name in enumerate(class_names):
            split = OneVsRestSplitter.split(true=true, probs=probs, class_idx=class_idx)
            if any(split.true.values()):
                class_to_array[class_name] = ROCPRCurveCalculator.compute_pr(
                    true=split.true, probs=split.probs
                )
            else:
                class_to_array[class_name] = np.empty(shape=(0, 3))
        return class_to_array
