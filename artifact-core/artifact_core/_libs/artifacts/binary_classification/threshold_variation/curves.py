from collections.abc import Hashable, Mapping, Sequence
from enum import Enum
from typing import Literal

import numpy as np
from sklearn.metrics import det_curve, precision_recall_curve, roc_curve

from artifact_core._base.typing.artifact_result import Array
from artifact_core._utils.collections.map_aligner import MapAligner

ThresholdVariationCurveTypeLiteral = Literal[
    "ROC", "PR", "DET", "TPR_THRESHOLD", "PRECISION_THRESHOLD"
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
        _, y_true, y_prob = MapAligner.align(left=true, right=probs)
        y_pos = np.asarray(y_true, dtype=int)
        arr_prob = np.asarray(y_prob, dtype=float)
        if curve_type is ThresholdVariationCurveType.ROC:
            return cls._compute_roc(y_pos=y_pos, y_prob=arr_prob)
        elif curve_type is ThresholdVariationCurveType.PR:
            return cls._compute_pr(y_pos=y_pos, y_prob=arr_prob)
        elif curve_type is ThresholdVariationCurveType.DET:
            return cls._compute_det(y_pos=y_pos, y_prob=arr_prob)
        elif curve_type is ThresholdVariationCurveType.RECALL_THRESHOLD:
            return cls._compute_recall_threshold(y_pos=y_pos, y_prob=arr_prob)
        elif curve_type is ThresholdVariationCurveType.PRECISION_THRESHOLD:
            return cls._compute_precision_threshold(y_pos=y_pos, y_prob=arr_prob)
        else:
            raise ValueError(f"Unsupported curve type: {curve_type}")

    @classmethod
    def _compute_roc(cls, y_pos: Array, y_prob: Array) -> Array:
        if not cls._has_both_classes(y_pos=y_pos):
            return np.empty(shape=(0, 3))
        fpr, tpr, thresholds = roc_curve(y_true=y_pos, y_score=y_prob, drop_intermediate=False)
        return np.column_stack([fpr, tpr, thresholds])

    @staticmethod
    def _compute_pr(y_pos: Array, y_prob: Array) -> Array:
        # Older versions of scikit-learn have another name for the second argument.
        precision, recall, thresholds = precision_recall_curve(y_pos, y_prob)
        # The last point, where nothing is predicted positive, comes without a threshold.
        return np.column_stack([recall, precision, np.append(thresholds, np.inf)])

    @classmethod
    def _compute_det(cls, y_pos: Array, y_prob: Array) -> Array:
        if not cls._has_both_classes(y_pos=y_pos):
            return np.empty(shape=(0, 3))
        fpr, fnr, thresholds = det_curve(y_true=y_pos, y_score=y_prob)
        return np.column_stack([fpr, fnr, thresholds])

    @classmethod
    def _compute_recall_threshold(cls, y_pos: Array, y_prob: Array) -> Array:
        _, tpr, thresholds = cls._compute_roc(y_pos=y_pos, y_prob=y_prob).T
        return cls._keep_finite(thresholds=thresholds, rates=tpr)

    @classmethod
    def _compute_precision_threshold(cls, y_pos: Array, y_prob: Array) -> Array:
        _, precision, thresholds = cls._compute_pr(y_pos=y_pos, y_prob=y_prob).T
        return cls._keep_finite(thresholds=thresholds, rates=precision)

    @staticmethod
    def _keep_finite(thresholds: Array, rates: Array) -> Array:
        arr_curve = np.column_stack([thresholds, rates])
        return arr_curve[np.isfinite(thresholds)]

    @staticmethod
    def _has_both_classes(y_pos: Array) -> bool:
        return bool(np.any(y_pos == 1) and np.any(y_pos == 0))
