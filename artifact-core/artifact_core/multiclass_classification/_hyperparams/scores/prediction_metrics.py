from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.multiclass_classification.average import (
    ClassAverage,
    ClassAverageLiteral,
)
from artifact_core._utils.enums.enum_resolver import EnumResolver


@dataclass(frozen=True)
class ClassAverageHyperparams(ArtifactHyperparams):
    average: ClassAverage

    @classmethod
    def build(cls, average: ClassAverage | ClassAverageLiteral) -> Self:
        average = EnumResolver.resolve(value=average, enum_class=ClassAverage)
        return cls(average=average)
