from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveType,
    ThresholdVariationCurveTypeLiteral,
)


@dataclass(frozen=True)
class ThresholdVariationCurvesHyperparams(ArtifactHyperparams):
    curve_types: Sequence[ThresholdVariationCurveType]

    @classmethod
    def build(
        cls,
        curve_types: Sequence[ThresholdVariationCurveType | ThresholdVariationCurveTypeLiteral],
    ) -> Self:
        ls_resolved = [
            curve_type
            if isinstance(curve_type, ThresholdVariationCurveType)
            else ThresholdVariationCurveType[curve_type]
            for curve_type in curve_types
        ]
        hyperparams = cls(curve_types=ls_resolved)
        return hyperparams
