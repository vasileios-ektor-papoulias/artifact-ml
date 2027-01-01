import pytest
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resource_specs.regression.spec import TargetSpec
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._resources import RegressionArtifactResources


@pytest.fixture
def resource_spec() -> TargetSpecProtocol:
    return TargetSpec(target_name="MaxHR")


@pytest.fixture
def true_store(resource_spec: TargetSpecProtocol) -> TargetStore:
    return TargetStore(target_spec=resource_spec, id_to_value={0: 1.0, 1: 2.0, 2: 4.0, 3: 5.0})


@pytest.fixture
def predicted_store(resource_spec: TargetSpecProtocol) -> TargetStore:
    return TargetStore(target_spec=resource_spec, id_to_value={3: 7.0, 2: 3.0, 1: 2.0, 0: 2.0})


@pytest.fixture
def resources(true_store: TargetStore, predicted_store: TargetStore) -> RegressionArtifactResources:
    return RegressionArtifactResources(true_store=true_store, predicted_store=predicted_store)
