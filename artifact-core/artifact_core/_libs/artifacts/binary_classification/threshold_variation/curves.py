from collections.abc import Hashable, Mapping, Sequence
from enum import Enum
from typing import Literal

import numpy as np
from sklearn.metrics import det_curve

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_curves import (
    ROCPRCurveCalculator,
)
from artifact_core._utils.collections.map_aligner import MapAligner

ThresholdVariationCurveTypeLiteral = Literal[
    "ROC", "PR", "DET", "RECALL_THRESHOLD", "PRECISION_THRESHOLD"
]


class ThresholdVariationCurveType(Enum):
    ROC = "roc"  # Receiver Operator Characteristic/ Recall vs FPR
    PR = "pr"  # Precision vs Recall
    DET = "det"  # Decision Error Tradeoff/ FNR vs FPR
    RECALL_THRESHOLD = "recall_threshold"  # Recall vs Decision Threshold
    PRECISION_THRESHOLD = "precision_threshold"  # Precision vs Decision Threshold


class ThresholdVariationCurveCalculator:
    @classmethod
    def compute_multiple(
        cls,
        curve_types: Sequence[ThresholdVariationCurveType],
        true: Mapping[Hashable, bool],
        probs: Mapping[Hashable, float],
    ) -> dict[ThresholdVariationCurveType, Array]:
        return {
            curve_type: cls.compute(curve_type=curve_type, true=true, probs=probs)
            for curve_type in curve_types
        }

    @classmethod
    def compute(
        cls,
        curve_type: ThresholdVariationCurveType,
        true: Mapping[Hashable, bool],
        probs: Mapping[Hashable, float],
    ) -> Array:
        if curve_type is ThresholdVariationCurveType.ROC:
            return ROCPRCurveCalculator.compute_roc(true=true, probs=probs)
        elif curve_type is ThresholdVariationCurveType.PR:
            return ROCPRCurveCalculator.compute_pr(true=true, probs=probs)
        elif curve_type is ThresholdVariationCurveType.DET:
            return cls._compute_det(true=true, probs=probs)
        elif curve_type is ThresholdVariationCurveType.RECALL_THRESHOLD:
            return cls._compute_recall_threshold(true=true, probs=probs)
        elif curve_type is ThresholdVariationCurveType.PRECISION_THRESHOLD:
            return cls._compute_precision_threshold(true=true, probs=probs)
        else:
            raise ValueError(f"Unsupported curve type: {curve_type}")

    @staticmethod
    def _compute_det(true: Mapping[Hashable, bool], probs: Mapping[Hashable, float]) -> Array:
        _, y_true, y_prob = MapAligner.align(left=true, right=probs)
        if len(set(y_true)) < 2:
            return np.empty(shape=(0, 3))
        fpr, fnr, thresholds = det_curve(
            y_true=np.asarray(y_true, dtype=int), y_score=np.asarray(y_prob, dtype=float)
        )
        return np.column_stack([fpr, fnr, thresholds])

    @classmethod
    def _compute_recall_threshold(
        cls, true: Mapping[Hashable, bool], probs: Mapping[Hashable, float]
    ) -> Array:
        _, tpr, thresholds = ROCPRCurveCalculator.compute_roc(true=true, probs=probs).T
        return cls._keep_finite(thresholds=thresholds, rates=tpr)

    @classmethod
    def _compute_precision_threshold(
        cls, true: Mapping[Hashable, bool], probs: Mapping[Hashable, float]
    ) -> Array:
        _, precision, thresholds = ROCPRCurveCalculator.compute_pr(true=true, probs=probs).T
        return cls._keep_finite(thresholds=thresholds, rates=precision)

    @staticmethod
    def _keep_finite(thresholds: Array, rates: Array) -> Array:
        arr_curve = np.column_stack([thresholds, rates])
        return arr_curve[np.isfinite(thresholds)]
