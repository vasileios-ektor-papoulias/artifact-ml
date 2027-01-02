from typing import Generic, TypeVar

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.classification.resources import ClassificationArtifactResources
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.validation.classification.resource_validator import (
    ClassificationResourceValidator,
)

ClassificationArtifactResourcesT = TypeVar(
    "ClassificationArtifactResourcesT",
    bound=ClassificationArtifactResources[
        ClassStore[ClassSpecProtocol], ClassificationResults[ClassSpecProtocol]
    ],
)
ClassSpecProtocolT = TypeVar("ClassSpecProtocolT", bound=ClassSpecProtocol)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


class ClassificationArtifact(
    Artifact[
        ClassificationArtifactResourcesT, ClassSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT
    ],
    Generic[
        ClassificationArtifactResourcesT, ClassSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT
    ],
):
    def _validate(
        self, resources: ClassificationArtifactResourcesT
    ) -> ClassificationArtifactResourcesT:
        ClassificationResourceValidator.validate(
            true_class_store=resources.true_class_store,
            classification_results=resources.classification_results,
            resource_spec=self._resource_spec,
        )
        return resources
