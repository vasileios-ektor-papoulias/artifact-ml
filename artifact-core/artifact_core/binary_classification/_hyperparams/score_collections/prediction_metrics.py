from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.prediction_metrics.calculator import (
    BinaryPredictionMetric,
    BinaryPredictionMetricLiteral,
)
from artifact_core._utils.enums.enum_resolver import EnumResolver


@dataclass(frozen=True)
class BinaryPredictionScoresHyperparams(ArtifactHyperparams):
    metric_types: Sequence[BinaryPredictionMetric]

    @classmethod
    def build(
        cls,
        metric_types: Sequence[BinaryPredictionMetric | BinaryPredictionMetricLiteral],
    ) -> Self:
        ls_resolved = [
            EnumResolver.resolve(value=metric_type, enum_class=BinaryPredictionMetric)
            for metric_type in metric_types
        ]
        hyperparams = cls(metric_types=ls_resolved)
        return hyperparams
