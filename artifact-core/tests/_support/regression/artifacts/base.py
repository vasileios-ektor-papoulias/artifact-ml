from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.regression.artifact import GenericRegressionArtifact

from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.resources import DummyRegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)

DummyRegressionArtifact = GenericRegressionArtifact[
    DummyRegressionArtifactResources,
    DummyTargetSpec,
    ArtifactHyperparamsT,
    ArtifactResultT,
]
