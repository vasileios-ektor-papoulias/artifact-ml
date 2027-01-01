from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.multiclass_classification.average import (
    ClassAverage,
    ClassAverageLiteral,
)


@dataclass(frozen=True)
class ClassAverageHyperparams(ArtifactHyperparams):
    average: ClassAverage

    @classmethod
    def build(cls, average: ClassAverage | ClassAverageLiteral) -> Self:
        average = average if isinstance(average, ClassAverage) else ClassAverage[average]
        return cls(average=average)


@dataclass(frozen=True)
class TopKAccuracyHyperparams(ArtifactHyperparams):
    k: int
