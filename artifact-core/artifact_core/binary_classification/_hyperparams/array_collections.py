from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.confusion.calculator import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.binary_classification.confusion.normalizer import (
    ConfusionNormalizationStrategyLiteral,
)

ConfusionMatrixCollectionHyperparamsT = TypeVar(
    "ConfusionMatrixCollectionHyperparamsT", bound="ConfusionMatrixCollectionHyperparams"
)


@dataclass(frozen=True)
class ConfusionMatrixCollectionHyperparams(ArtifactHyperparams):
    normalization_types: Sequence[ConfusionMatrixNormalizationStrategy]

    @classmethod
    def build(
        cls: type[ConfusionMatrixCollectionHyperparamsT],
        normalization_types: Sequence[
            ConfusionMatrixNormalizationStrategy | ConfusionNormalizationStrategyLiteral
        ],
    ) -> ConfusionMatrixCollectionHyperparamsT:
        normalization_types_resolved = [
            normalization_type
            if isinstance(normalization_type, ConfusionMatrixNormalizationStrategy)
            else ConfusionMatrixNormalizationStrategy[normalization_type]
            for normalization_type in normalization_types
        ]
        hyperparams = cls(normalization_types=normalization_types_resolved)
        return hyperparams
