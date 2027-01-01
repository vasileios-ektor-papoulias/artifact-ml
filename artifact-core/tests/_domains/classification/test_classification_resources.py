import pytest
from artifact_core._domains.classification.resources import ClassificationArtifactResources

from tests._domains.classification.conftest import MakeClassificationResults, MakeClassStore
from tests._domains.classification.dummy.resource_spec import DummyClassSpec


@pytest.mark.unit
def test_serialize(
    make_class_store: MakeClassStore, make_classification_results: MakeClassificationResults
):
    class_spec = DummyClassSpec(class_names=["cat", "dog"], label_name="target")
    resources = ClassificationArtifactResources(
        true_class_store=make_class_store(class_spec, {0: 0, 1: 1}),
        classification_results=make_classification_results(class_spec, {0: 1}),
    )
    assert resources.serialize() == {
        "0": {"true": "cat", "predicted": "dog"},
        "1": {"true": "dog", "predicted": None},
    }
