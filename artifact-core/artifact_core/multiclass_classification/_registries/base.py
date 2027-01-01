from typing import TypeVar

from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.classification.registry import ClassificationArtifactRegistry
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


MulticlassClassificationArtifactRegistry = ClassificationArtifactRegistry[
    MulticlassClassStore, MulticlassClassificationResults, ClassSpecProtocol, ArtifactResultT
]
