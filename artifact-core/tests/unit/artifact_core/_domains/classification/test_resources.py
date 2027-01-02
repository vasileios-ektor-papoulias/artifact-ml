import pytest
from artifact_core._domains.classification.resources import ClassificationArtifactResources

from tests._support.classification.resource_spec import DummyClassSpec
from tests._support.classification.stores import (
    make_class_store,
    make_classification_results,
)


def test_serialize() -> None:
    class_spec = DummyClassSpec(class_names=["cat", "dog"], label_name="target")
    resources = ClassificationArtifactResources(
        true_class_store=make_class_store(class_spec=class_spec, id_to_class_idx={0: 0, 1: 1}),
        classification_results=make_classification_results(
            class_spec=class_spec, id_to_predicted_class_idx={0: 1}
        ),
    )
    assert resources.serialize() == {
        "0": {"true": "cat", "predicted": "dog"},
        "1": {"true": "dog", "predicted": None},
    }


def test_serialize_keeps_the_order_of_the_true_classes() -> None:
    class_spec = DummyClassSpec(class_names=["cat", "dog"], label_name="target")
    ids = [f"item_{number}" for number in range(50, 0, -1)]
    resources = ClassificationArtifactResources(
        true_class_store=make_class_store(
            class_spec=class_spec, id_to_class_idx={identifier: 0 for identifier in ids}
        ),
        classification_results=make_classification_results(
            class_spec=class_spec,
            id_to_predicted_class_idx={identifier: 1 for identifier in reversed(ids)},
        ),
    )
    assert list(resources.serialize()) == ids


def test_serialize_raises_on_identifiers_written_alike() -> None:
    class_spec = DummyClassSpec(class_names=["cat", "dog"], label_name="target")
    resources = ClassificationArtifactResources(
        true_class_store=make_class_store(class_spec=class_spec, id_to_class_idx={1: 0, "1": 1}),
        classification_results=make_classification_results(
            class_spec=class_spec, id_to_predicted_class_idx={1: 1, "1": 0}
        ),
    )
    with pytest.raises(ValueError, match="^Identifiers 1 and '1' are both written as '1'"):
        resources.serialize()
