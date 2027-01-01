import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.fixture
def resource_spec() -> ClassSpecProtocol:
    return ClassSpec(class_names=["A", "B", "C"], label_name="target")


@pytest.fixture
def true_class_store(resource_spec: ClassSpecProtocol) -> MulticlassClassStore:
    return MulticlassClassStore.from_class_names_and_spec(
        class_spec=resource_spec, id_to_class={0: "A", 1: "B", 2: "C", 3: "A"}
    )


@pytest.fixture
def classification_results(resource_spec: ClassSpecProtocol) -> MulticlassClassificationResults:
    return MulticlassClassificationResults.from_spec(
        class_spec=resource_spec,
        id_to_class={0: "A", 1: "B", 2: "B", 3: "C"},
        id_to_probs={
            0: [0.7, 0.2, 0.1],
            1: [0.1, 0.5, 0.4],
            2: [0.1, 0.6, 0.3],
            3: [0.2, 0.2, 0.6],
        },
    )


@pytest.fixture
def resources(
    true_class_store: MulticlassClassStore, classification_results: MulticlassClassificationResults
) -> MulticlassClassificationArtifactResources:
    return MulticlassClassificationArtifactResources.from_stores(
        true_class_store=true_class_store, classification_results=classification_results
    )
