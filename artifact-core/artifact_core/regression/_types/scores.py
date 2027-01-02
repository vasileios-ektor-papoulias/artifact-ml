from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score
from artifact_core.regression._resources import RegressionArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionScoreType(
    ArtifactType[RegressionArtifactResourcesBase, Score, ArtifactHyperparamsT]
): ...


class RegressionScores(ArtifactCatalog):
    MAE = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    MSE = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    RMSE = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    MEDIAN_ABSOLUTE_ERROR = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    MAX_ERROR = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    MEAN_ERROR = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    R2 = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    EXPLAINED_VARIANCE = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    MAPE = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    PEARSON_CORRELATION = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
    SPEARMAN_CORRELATION = RegressionScoreType(hyperparams_class=NoArtifactHyperparams)
