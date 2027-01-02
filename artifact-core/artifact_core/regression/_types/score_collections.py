from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection
from artifact_core.regression._hyperparams.score_collections.residuals import (
    AbsoluteErrorQuantilesHyperparams,
    ResidualStatsHyperparams,
    TrueValueBinsHyperparams,
)
from artifact_core.regression._resources import RegressionArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionScoreCollectionType(
    ArtifactType[RegressionArtifactResourcesBase, ScoreCollection, ArtifactHyperparamsT]
): ...


class RegressionScoreCollections(ArtifactCatalog):
    RESIDUAL_STATS = RegressionScoreCollectionType(hyperparams_class=ResidualStatsHyperparams)
    ABSOLUTE_ERROR_QUANTILES = RegressionScoreCollectionType(
        hyperparams_class=AbsoluteErrorQuantilesHyperparams
    )
    MAE_BY_TRUE_VALUE_BIN = RegressionScoreCollectionType(
        hyperparams_class=TrueValueBinsHyperparams
    )
