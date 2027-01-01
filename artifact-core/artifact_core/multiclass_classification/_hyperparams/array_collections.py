from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
    ConfusionNormalizationStrategyLiteral,
)


@dataclass(frozen=True)
class ConfusionMatrixCollectionHyperparams(ArtifactHyperparams):
    normalization_types: Sequence[ConfusionMatrixNormalizationStrategy]

    @classmethod
    def build(
        cls,
        normalization_types: Sequence[
            ConfusionMatrixNormalizationStrategy | ConfusionNormalizationStrategyLiteral
        ],
    ) -> Self:
        return cls(
            normalization_types=[
                normalization
                if isinstance(normalization, ConfusionMatrixNormalizationStrategy)
                else ConfusionMatrixNormalizationStrategy[normalization]
                for normalization in normalization_types
            ]
        )
