from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveType,
    ThresholdVariationCurveTypeLiteral,
)
from artifact_core._utils.enums.enum_resolver import EnumResolver


@dataclass(frozen=True)
class ThresholdVariationCurvesHyperparams(ArtifactHyperparams):
    curve_types: Sequence[ThresholdVariationCurveType]

    @classmethod
    def build(
        cls,
        curve_types: Sequence[ThresholdVariationCurveType | ThresholdVariationCurveTypeLiteral],
    ) -> Self:
        ls_resolved = [
            EnumResolver.resolve(value=curve_type, enum_class=ThresholdVariationCurveType)
            for curve_type in curve_types
        ]
        hyperparams = cls(curve_types=ls_resolved)
        return hyperparams
