from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.score_distribution.calculator import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplitLiteral,
)


@dataclass(frozen=True)
class ScoreStatsBySplitHyperparams(ArtifactHyperparams):
    split_types: Sequence[BinarySampleSplit]

    @classmethod
    def build(
        cls,
        split_types: Sequence[BinarySampleSplit | BinarySampleSplitLiteral],
    ) -> Self:
        ls_resolved = [
            split_type
            if isinstance(split_type, BinarySampleSplit)
            else BinarySampleSplit[split_type]
            for split_type in split_types
        ]
        hyperparams = cls(split_types=ls_resolved)
        return hyperparams
