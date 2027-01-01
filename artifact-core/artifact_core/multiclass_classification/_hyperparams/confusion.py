from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
    ConfusionNormalizationStrategyLiteral,
)


@dataclass(frozen=True)
class ConfusionMatrixHyperparams(ArtifactHyperparams):
    normalization: ConfusionMatrixNormalizationStrategy

    @classmethod
    def build(
        cls,
        normalization: ConfusionMatrixNormalizationStrategy | ConfusionNormalizationStrategyLiteral,
    ) -> Self:
        if not isinstance(normalization, ConfusionMatrixNormalizationStrategy):
            normalization = ConfusionMatrixNormalizationStrategy[normalization]
        return cls(normalization=normalization)


@dataclass(frozen=True)
class ConfusionMatricesHyperparams(ArtifactHyperparams):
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
                ConfusionMatrixHyperparams.build(normalization=normalization).normalization
                for normalization in normalization_types
            ]
        )
