from collections.abc import Hashable, Mapping

import numpy as np

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.regression.residuals.calculator import ResidualCalculator
from artifact_core._utils.collections.map_aligner import MapAligner


class RegressionScatterCalculator:
    @staticmethod
    def compute_predicted_vs_true(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        _, true_values, predicted_values = MapAligner.align(left=true, right=predicted)
        return np.column_stack([true_values, predicted_values])

    @staticmethod
    def compute_residuals_vs_predicted(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Array:
        _, _, predicted_values = MapAligner.align(left=true, right=predicted)
        residuals = ResidualCalculator.compute_residuals(true=true, predicted=predicted)
        return np.column_stack([predicted_values, residuals])
