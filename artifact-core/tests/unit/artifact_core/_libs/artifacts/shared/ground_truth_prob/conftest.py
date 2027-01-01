import pytest
from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.classification.class_store import (  # noqa: E501
    ClassStore,
)
from artifact_core._libs.resources.classification.classification_results import (  # noqa: E501
    ClassificationResults,
)
from artifact_core._libs.resources.classification.distribution_store import ClassDistributionStore


@pytest.fixture
def class_names() -> list[str]:
    return ["A", "B", "C"]


@pytest.fixture
def class_spec(class_names: list[str]) -> ClassSpec:
    return ClassSpec(class_names=class_names, label_name="target")


@pytest.fixture
def true_class_store(class_spec: ClassSpec) -> ClassStore:
    return ClassStore(class_spec=class_spec)


@pytest.fixture
def classification_results(class_spec: ClassSpec) -> ClassificationResults:
    return ClassificationResults(
        pred_store=ClassStore(class_spec=class_spec),
        distn_store=ClassDistributionStore(class_spec=class_spec),
    )
