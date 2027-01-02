from typing import Generic, TypeVar

from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.regression.resources import GenericRegressionArtifactResources
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._libs.validation.regression.resource_validator import RegressionResourceValidator

RegressionArtifactResourcesT = TypeVar(
    "RegressionArtifactResourcesT", bound=GenericRegressionArtifactResources[TargetStore]
)
TargetSpecProtocolT = TypeVar("TargetSpecProtocolT", bound=TargetSpecProtocol)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


class GenericRegressionArtifact(
    Artifact[
        RegressionArtifactResourcesT, TargetSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT
    ],
    Generic[
        RegressionArtifactResourcesT, TargetSpecProtocolT, ArtifactHyperparamsT, ArtifactResultT
    ],
):
    def _validate(self, resources: RegressionArtifactResourcesT) -> RegressionArtifactResourcesT:
        RegressionResourceValidator.validate(
            true_store=resources.true_store,
            predicted_store=resources.predicted_store,
            resource_spec=self._resource_spec,
        )
        return resources
