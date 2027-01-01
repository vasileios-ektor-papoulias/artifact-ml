from collections.abc import Hashable, Mapping

import numpy as np

from artifact_core._base.typing.artifact_result import Array
from artifact_core._utils.collections.map_aligner import MapAligner


class ResidualCalculator:
    @classmethod
    def compute_absolute_errors(
        cls, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        return np.abs(cls.compute_residuals(true=true, predicted=predicted))

    @staticmethod
    def compute_residuals(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        _, y_true, y_pred = MapAligner.align(left=true, right=predicted)
        return np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
