from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
    ConfusionNormalizationStrategyLiteral,
)
from artifact_core._utils.enums.enum_resolver import EnumResolver


@dataclass(frozen=True)
class NormalizedConfusionCountsHyperparams(ArtifactHyperparams):
    normalization: ConfusionMatrixNormalizationStrategy

    @classmethod
    def build(
        cls,
        normalization: ConfusionMatrixNormalizationStrategy | ConfusionNormalizationStrategyLiteral,
    ) -> Self:
        normalization = EnumResolver.resolve(
            value=normalization, enum_class=ConfusionMatrixNormalizationStrategy
        )
        hyperparams = cls(normalization=normalization)
        return hyperparams
