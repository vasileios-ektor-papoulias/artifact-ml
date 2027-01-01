from abc import abstractmethod
from typing import Generic, TypeVar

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
from artifact_core._domains.classification.artifact import ClassificationArtifact
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResourcesBase,
)

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationArtifact(
    ClassificationArtifact[
        MulticlassClassificationArtifactResourcesBase,
        ClassSpecProtocol,
        ArtifactHyperparamsT,
        ArtifactResultT,
    ],
    Generic[ArtifactHyperparamsT, ArtifactResultT],
):
    @abstractmethod
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> ArtifactResultT: ...

    def _compute(self, resources: MulticlassClassificationArtifactResourcesBase) -> ArtifactResultT:
        return self._evaluate_classification(
            true_class_store=resources.true_class_store,
            classification_results=resources.classification_results,
        )


MulticlassClassificationScore = MulticlassClassificationArtifact[ArtifactHyperparamsT, Score]
MulticlassClassificationArray = MulticlassClassificationArtifact[ArtifactHyperparamsT, Array]
MulticlassClassificationPlot = MulticlassClassificationArtifact[ArtifactHyperparamsT, Plot]
MulticlassClassificationScoreCollection = MulticlassClassificationArtifact[
    ArtifactHyperparamsT, ScoreCollection
]
MulticlassClassificationArrayCollection = MulticlassClassificationArtifact[
    ArtifactHyperparamsT, ArrayCollection
]
MulticlassClassificationPlotCollection = MulticlassClassificationArtifact[
    ArtifactHyperparamsT, PlotCollection
]
