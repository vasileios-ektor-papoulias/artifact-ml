from typing import TypeVar

from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.regression.registry import GenericRegressionArtifactRegistry

from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.resources import DummyTargetStore

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)

DummyRegressionRegistry = GenericRegressionArtifactRegistry[
    DummyTargetStore, DummyTargetSpec, ArtifactResultT
]
