from typing import TypeVar

from artifact_core.regression.spi import RegressionArtifactResources

from artifact_experiment._base.components.resources.artifact import ArtifactCallbackResources

RegressionArtifactResourcesTCov = TypeVar(
    "RegressionArtifactResourcesTCov", bound=RegressionArtifactResources, covariant=True
)


GenericRegressionCallbackResources = ArtifactCallbackResources[RegressionArtifactResourcesTCov]
