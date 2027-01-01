from typing import TypeVar

from artifact_core._base.orchestration.registry import ArtifactRegistry
from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.classification.resources import ClassificationArtifactResources
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)

ClassStoreT = TypeVar("ClassStoreT", bound=ClassStore[ClassSpecProtocol])
ClassificationResultsT = TypeVar(
    "ClassificationResultsT", bound=ClassificationResults[ClassSpecProtocol]
)
ClassSpecProtocolT = TypeVar("ClassSpecProtocolT", bound=ClassSpecProtocol)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


ClassificationArtifactRegistry = ArtifactRegistry[
    ClassificationArtifactResources[ClassStoreT, ClassificationResultsT],
    ClassSpecProtocolT,
    ArtifactResultT,
]
