from dataclasses import dataclass
from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.confusion.calculator import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.binary_classification.confusion.normalizer import (
    ConfusionNormalizationStrategyLiteral,
)

ConfusionMatrixHyperparamsT = TypeVar(
    "ConfusionMatrixHyperparamsT", bound="ConfusionMatrixHyperparams"
)


@dataclass(frozen=True)
class ConfusionMatrixHyperparams(ArtifactHyperparams):
    normalization: ConfusionMatrixNormalizationStrategy

    @classmethod
    def build(
        cls: type[ConfusionMatrixHyperparamsT],
        normalization: ConfusionMatrixNormalizationStrategy | ConfusionNormalizationStrategyLiteral,
    ) -> ConfusionMatrixHyperparamsT:
        normalization = (
            normalization
            if isinstance(normalization, ConfusionMatrixNormalizationStrategy)
            else ConfusionMatrixNormalizationStrategy[normalization]
        )
        hyperparams = cls(normalization=normalization)
        return hyperparams
