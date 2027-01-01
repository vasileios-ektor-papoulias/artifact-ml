from collections.abc import Hashable, Mapping

import numpy as np
from sklearn.metrics import log_loss

from artifact_core._base.typing.artifact_result import Array
from artifact_core._utils.collections.map_aligner import MapAligner


class MulticlassProbabilityMetricCalculator:
    @staticmethod
    def compute_top_k_accuracy(
        true: Mapping[Hashable, int], probs: Mapping[Hashable, Array], k: int
    ) -> float:
        if k < 1:
            raise ValueError(f"Top-k accuracy needs a k of at least 1, got {k}.")
        _, y_true, seq_probs = MapAligner.align(left=true, right=probs)
        arr_probs = np.stack(seq_probs)
        probs_true = arr_probs[np.arange(len(y_true)), y_true]
        # The true class counts itself. A class that is as probable as the true one goes before it.
        ranks_true = (arr_probs >= probs_true[:, np.newaxis]).sum(axis=1)
        return float(np.mean(ranks_true <= k))

    @staticmethod
    def compute_log_loss(true: Mapping[Hashable, int], probs: Mapping[Hashable, Array]) -> float:
        _, y_true, seq_probs = MapAligner.align(left=true, right=probs)
        arr_probs = np.stack(seq_probs).astype(float)
        # Probabilities of lower precision do not sum to exactly 1, which scikit-learn warns about.
        arr_probs /= arr_probs.sum(axis=1, keepdims=True)
        # By position: the name of the second argument depends on the version of scikit-learn.
        return float(log_loss(y_true, arr_probs, labels=range(arr_probs.shape[1])))
