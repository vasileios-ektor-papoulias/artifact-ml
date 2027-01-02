from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Score
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._libs.validation.regression.resource_validator import RegressionResourceValidator
from artifact_core.regression._artifacts.base import RegressionArtifact
from artifact_core.regression._resources import RegressionArtifactResources
from pytest_mock import MockerFixture


class DummyRegressionArtifact(RegressionArtifact[NoArtifactHyperparams, Score]):
    def _evaluate_regression(self, true_store: TargetStore, predicted_store: TargetStore) -> float:
        return true_store.get(identifier=0) - predicted_store.get(identifier=0)


def test_compute(
    mocker: MockerFixture,
    resource_spec: TargetSpecProtocol,
    resources: RegressionArtifactResources,
    true_store: TargetStore,
    predicted_store: TargetStore,
) -> None:
    validate = mocker.patch.object(target=RegressionResourceValidator, attribute="validate")
    artifact = DummyRegressionArtifact(
        resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )
    assert artifact.compute(resources=resources) == -1.0
    validate.assert_called_once_with(
        true_store=true_store, predicted_store=predicted_store, resource_spec=resource_spec
    )
