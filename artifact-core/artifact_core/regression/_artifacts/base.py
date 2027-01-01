from abc import abstractmethod
from typing import Generic, TypeVar

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    ArtifactResult,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._libs.validation.regression.resource_validator import RegressionResourceValidator
from artifact_core.regression._resources import RegressionArtifactResources

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionArtifact(
    Artifact[
        RegressionArtifactResources, TargetSpecProtocol, ArtifactHyperparamsT, ArtifactResultT
    ],
    Generic[ArtifactHyperparamsT, ArtifactResultT],
):
    @abstractmethod
    def _evaluate_regression(
        self, true_store: TargetStore, predicted_store: TargetStore
    ) -> ArtifactResultT: ...

    def _compute(self, resources: RegressionArtifactResources) -> ArtifactResultT:
        return self._evaluate_regression(
            true_store=resources.true_store, predicted_store=resources.predicted_store
        )

    def _validate(self, resources: RegressionArtifactResources) -> RegressionArtifactResources:
        RegressionResourceValidator.validate(
            true_store=resources.true_store, predicted_store=resources.predicted_store
        )
        return resources


RegressionScore = RegressionArtifact[ArtifactHyperparamsT, Score]
RegressionArray = RegressionArtifact[ArtifactHyperparamsT, Array]
RegressionPlot = RegressionArtifact[ArtifactHyperparamsT, Plot]
RegressionScoreCollection = RegressionArtifact[ArtifactHyperparamsT, ScoreCollection]
RegressionArrayCollection = RegressionArtifact[ArtifactHyperparamsT, ArrayCollection]
RegressionPlotCollection = RegressionArtifact[ArtifactHyperparamsT, PlotCollection]
