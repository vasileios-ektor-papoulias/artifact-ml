from collections.abc import Hashable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.regression.residuals.calculator import ResidualCalculator


@dataclass(frozen=True)
class NormalLine:
    mean: float
    std: float


class ResidualQQCalculator:
    @staticmethod
    def compute(true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]) -> Array:
        residuals = np.sort(ResidualCalculator.compute_residuals(true=true, predicted=predicted))
        # The share of a normal distribution below each residual, taken at the middle of its step.
        shares = (np.arange(len(residuals)) + 0.5) / len(residuals)
        return np.column_stack([norm.ppf(q=shares), residuals])

    @staticmethod
    def compute_normal_line(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> NormalLine:
        residuals = ResidualCalculator.compute_residuals(true=true, predicted=predicted)
        return NormalLine(mean=float(residuals.mean()), std=float(residuals.std()))
