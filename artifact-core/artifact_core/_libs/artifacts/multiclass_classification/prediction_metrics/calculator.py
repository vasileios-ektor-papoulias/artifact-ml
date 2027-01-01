from collections.abc import Callable, Hashable, Mapping, Sequence
from enum import Enum
from typing import Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.average import ClassAverage
from artifact_core._utils.collections.map_aligner import MapAligner


class MulticlassPredictionMetric(Enum):
    ACCURACY = "accuracy"
    BALANCED_ACCURACY = "balanced_accuracy"
    MCC = "mcc"
    COHEN_KAPPA = "cohen_kappa"


class ClassPredictionMetric(Enum):
    PRECISION = "precision"
    RECALL = "recall"
    F1 = "f1"


class MulticlassPredictionMetricCalculator:
    _zero_division: Literal["warn"] = "warn"

    @classmethod
    def compute(
        cls,
        metric_type: MulticlassPredictionMetric,
        true: Mapping[Hashable, int],
        predicted: Mapping[Hashable, int],
    ) -> float:
        _, y_true, y_pred = MapAligner.align(left=true, right=predicted)
        if metric_type is MulticlassPredictionMetric.ACCURACY:
            return float(accuracy_score(y_true=y_true, y_pred=y_pred))
        elif metric_type is MulticlassPredictionMetric.BALANCED_ACCURACY:
            return cls._compute_balanced_accuracy(y_true=y_true, y_pred=y_pred)
        elif metric_type is MulticlassPredictionMetric.MCC:
            return float(matthews_corrcoef(y_true=y_true, y_pred=y_pred))
        elif metric_type is MulticlassPredictionMetric.COHEN_KAPPA:
            return float(cohen_kappa_score(y1=y_true, y2=y_pred))
        else:
            raise ValueError(f"Unsupported prediction metric: {metric_type}")

    @classmethod
    def compute_average(
        cls,
        metric_type: ClassPredictionMetric,
        true: Mapping[Hashable, int],
        predicted: Mapping[Hashable, int],
        average: ClassAverage,
    ) -> float:
        compute_metric = cls._get_metric_function(metric_type=metric_type)
        _, y_true, y_pred = MapAligner.align(left=true, right=predicted)
        score = compute_metric(
            y_true=y_true, y_pred=y_pred, average=average.value, zero_division=cls._zero_division
        )
        return float(score)

    @classmethod
    def compute_by_class(
        cls,
        metric_type: ClassPredictionMetric,
        true: Mapping[Hashable, int],
        predicted: Mapping[Hashable, int],
        class_names: Sequence[str],
    ) -> dict[str, float]:
        _, y_true, y_pred = MapAligner.align(left=true, right=predicted)
        values = cls._get_metric_function(metric_type=metric_type)(
            y_true=y_true,
            y_pred=y_pred,
            labels=range(len(class_names)),
            average=None,
            zero_division=cls._zero_division,
        )
        return {
            class_name: float(value) for class_name, value in zip(class_names, np.asarray(values))
        }

    @staticmethod
    def compute_n_items_by_class(
        true: Mapping[Hashable, int], class_names: Sequence[str]
    ) -> dict[str, float]:
        counts = np.bincount(list(true.values()), minlength=len(class_names))
        return {class_name: float(count) for class_name, count in zip(class_names, counts)}

    @staticmethod
    def _compute_balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
        # scikit-learn's own function warns if a class without items is predicted.
        classes_with_items = sorted(set(y_true))
        return float(
            recall_score(y_true=y_true, y_pred=y_pred, labels=classes_with_items, average="macro")
        )

    @staticmethod
    def _get_metric_function(metric_type: ClassPredictionMetric) -> Callable[..., float | Array]:
        if metric_type is ClassPredictionMetric.PRECISION:
            return precision_score
        elif metric_type is ClassPredictionMetric.RECALL:
            return recall_score
        elif metric_type is ClassPredictionMetric.F1:
            return f1_score
        else:
            raise ValueError(f"Unsupported prediction metric of one class: {metric_type}")
