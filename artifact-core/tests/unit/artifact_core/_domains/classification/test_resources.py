from artifact_core._domains.classification.resources import ClassificationArtifactResources

from tests._support.classification.resource_spec import DummyClassSpec
from tests._support.classification.stores import (
    make_class_store,
    make_classification_results,
)


def test_serialize() -> None:
    class_spec = DummyClassSpec(class_names=["cat", "dog"], label_name="target")
    resources = ClassificationArtifactResources(
        true_class_store=make_class_store(class_spec, {0: 0, 1: 1}),
        classification_results=make_classification_results(class_spec, {0: 1}),
    )
    assert resources.serialize() == {
        "0": {"true": "cat", "predicted": "dog"},
        "1": {"true": "dog", "predicted": None},
    }
