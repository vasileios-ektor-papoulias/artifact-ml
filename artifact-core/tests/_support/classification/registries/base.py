from typing import TypeVar

from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.classification.registry import (
    ClassificationArtifactRegistry,
)

from tests._support.classification.resource_spec import DummyClassSpec
from tests._support.classification.resources import (
    DummyClassificationResults,
    DummyClassStore,
)

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)

DummyClassificationRegistry = ClassificationArtifactRegistry[
    DummyClassStore,
    DummyClassificationResults,
    DummyClassSpec,
    ArtifactResultT,
]
