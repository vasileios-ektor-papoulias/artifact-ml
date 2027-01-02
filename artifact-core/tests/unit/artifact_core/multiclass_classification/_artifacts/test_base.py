from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Score
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core._libs.validation.classification.resource_validator import (
    ClassificationResourceValidator,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationArtifact
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)
from pytest_mock import MockerFixture


class DummyMulticlassClassificationArtifact(
    MulticlassClassificationArtifact[NoArtifactHyperparams, Score]
):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        _ = true_class_store
        _ = classification_results
        return 1.0


def test_resource_validation(
    mocker: MockerFixture,
    resource_spec: ClassSpecProtocol,
    true_class_store: MulticlassClassStore,
    classification_results: MulticlassClassificationResults,
) -> None:
    patch_validate = mocker.patch.object(
        target=ClassificationResourceValidator,
        attribute="validate",
        wraps=ClassificationResourceValidator.validate,
    )
    artifact = DummyMulticlassClassificationArtifact(
        resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )
    resources = MulticlassClassificationArtifactResources.from_stores(
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    result = artifact.compute(resources=resources)
    patch_validate.assert_called_once_with(
        true_class_store=true_class_store,
        classification_results=classification_results,
        resource_spec=resource_spec,
    )
    assert result == 1.0
