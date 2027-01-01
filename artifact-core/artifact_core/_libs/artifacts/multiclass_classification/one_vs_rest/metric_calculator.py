from collections.abc import Hashable, Mapping, Sequence

import numpy as np

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.average import ClassAverage
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.splitter import (
    OneVsRestSplitter,
)
from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetric,
    ThresholdVariationMetricCalculator,
)


class OneVsRestMetricCalculator:
    @classmethod
    def compute_average(
        cls,
        metric_type: ThresholdVariationMetric,
        true: Mapping[Hashable, int],
        probs: Mapping[Hashable, Array],
        n_classes: int,
        average: ClassAverage,
    ) -> float:
        if average is ClassAverage.MICRO:
            pooled = OneVsRestSplitter.split_and_pool(true=true, probs=probs, n_classes=n_classes)
            return ThresholdVariationMetricCalculator.compute(
                metric_type=metric_type, true=pooled.true, probs=pooled.probs
            )
        values = cls._compute_values(
            metric_type=metric_type, true=true, probs=probs, n_classes=n_classes
        )
        if average is ClassAverage.MACRO:
            return float(np.mean(values))
        elif average is ClassAverage.WEIGHTED:
            n_items = np.bincount(list(true.values()), minlength=n_classes)
            has_items = n_items > 0
            return float(np.average(a=values[has_items], weights=n_items[has_items]))
        else:
            raise ValueError(f"Unsupported average over the classes: {average}")

    @classmethod
    def compute_by_class(
        cls,
        metric_type: ThresholdVariationMetric,
        true: Mapping[Hashable, int],
        probs: Mapping[Hashable, Array],
        class_names: Sequence[str],
    ) -> dict[str, float]:
        values = cls._compute_values(
            metric_type=metric_type, true=true, probs=probs, n_classes=len(class_names)
        )
        return {class_name: float(value) for class_name, value in zip(class_names, values)}

    @staticmethod
    def _compute_values(
        metric_type: ThresholdVariationMetric,
        true: Mapping[Hashable, int],
        probs: Mapping[Hashable, Array],
        n_classes: int,
    ) -> Array:
        ls_splits = [
            OneVsRestSplitter.split(true=true, probs=probs, class_idx=class_idx)
            for class_idx in range(n_classes)
        ]
        return np.array(
            [
                ThresholdVariationMetricCalculator.compute(
                    metric_type=metric_type, true=split.true, probs=split.probs
                )
                for split in ls_splits
            ]
        )
