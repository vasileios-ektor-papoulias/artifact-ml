import numpy as np
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._artifacts.base import RegressionArrayCollection
from artifact_core.regression._registries.array_collections import RegressionArrayCollectionRegistry
from artifact_core.regression._resources import RegressionArtifactResources
from artifact_core.regression._types.array_collections import RegressionArrayCollectionType


class CustomArrayCollections(ArtifactCatalog):
    CUSTOM = RegressionArrayCollectionType(hyperparams_class=NoArtifactHyperparams)


# A subclass holds its own artifacts, so the toolkit's registry stays as it is.
class CustomRegistry(RegressionArrayCollectionRegistry):
    pass


@CustomRegistry.register_artifact(artifact_type=CustomArrayCollections.CUSTOM)
class CustomArrayCollection(RegressionArrayCollection[NoArtifactHyperparams]):
    def _evaluate_regression(
        self, true_store: TargetStore, predicted_store: TargetStore
    ) -> dict[str, Array]:
        return {"CUSTOM": np.array([1.0])}


def test_get(resource_spec: TargetSpecProtocol) -> None:
    artifact = CustomRegistry.get(
        artifact_type=CustomArrayCollections.CUSTOM, resource_spec=resource_spec
    )
    result = artifact.compute(
        resources=RegressionArtifactResources.from_spec(
            target_spec=resource_spec, true={0: 1.0}, predicted={0: 2.0}
        )
    )
    assert artifact.resource_spec == resource_spec
    assert list(result) == ["CUSTOM"]
