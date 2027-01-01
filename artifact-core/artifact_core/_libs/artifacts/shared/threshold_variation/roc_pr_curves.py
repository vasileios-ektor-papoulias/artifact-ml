from collections.abc import Hashable, Mapping

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from artifact_core._base.typing.artifact_result import Array
from artifact_core._utils.collections.map_aligner import MapAligner


class ROCPRCurveCalculator:
    @staticmethod
    def compute_roc(true: Mapping[Hashable, bool], probs: Mapping[Hashable, float]) -> Array:
        _, y_true, y_prob = MapAligner.align(left=true, right=probs)
        if len(set(y_true)) < 2:
            return np.empty(shape=(0, 3))
        fpr, tpr, thresholds = roc_curve(
            y_true=np.asarray(y_true, dtype=int),
            y_score=np.asarray(y_prob, dtype=float),
            drop_intermediate=False,
        )
        return np.column_stack([fpr, tpr, thresholds])

    @staticmethod
    def compute_pr(true: Mapping[Hashable, bool], probs: Mapping[Hashable, float]) -> Array:
        _, y_true, y_prob = MapAligner.align(left=true, right=probs)
        # Older versions of scikit-learn have another name for the second argument.
        precision, recall, thresholds = precision_recall_curve(
            np.asarray(y_true, dtype=int), np.asarray(y_prob, dtype=float)
        )
        # The last point, where nothing is predicted positive, comes without a threshold.
        return np.column_stack([recall, precision, np.append(thresholds, np.inf)])
