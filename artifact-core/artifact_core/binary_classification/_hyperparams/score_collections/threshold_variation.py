from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetric,
    ThresholdVariationMetricLiteral,
)


@dataclass(frozen=True)
class ThresholdVariationScoresHyperparams(ArtifactHyperparams):
    metric_types: Sequence[ThresholdVariationMetric]

    @classmethod
    def build(
        cls,
        metric_types: Sequence[ThresholdVariationMetric | ThresholdVariationMetricLiteral],
    ) -> Self:
        ls_resolved = [
            metric_type
            if isinstance(metric_type, ThresholdVariationMetric)
            else ThresholdVariationMetric[metric_type]
            for metric_type in metric_types
        ]
        hyperparams = cls(metric_types=ls_resolved)
        return hyperparams
