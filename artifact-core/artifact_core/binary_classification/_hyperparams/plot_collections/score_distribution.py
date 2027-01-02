from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
    BinarySampleSplitLiteral,
)
from artifact_core._utils.enums.enum_resolver import EnumResolver


@dataclass(frozen=True)
class ScoreDistributionPlotsHyperparams(ArtifactHyperparams):
    split_types: Sequence[BinarySampleSplit]

    @classmethod
    def build(
        cls,
        split_types: Sequence[BinarySampleSplit | BinarySampleSplitLiteral],
    ) -> Self:
        ls_resolved = [
            EnumResolver.resolve(value=split_type, enum_class=BinarySampleSplit)
            for split_type in split_types
        ]
        hyperparams = cls(split_types=ls_resolved)
        return hyperparams
