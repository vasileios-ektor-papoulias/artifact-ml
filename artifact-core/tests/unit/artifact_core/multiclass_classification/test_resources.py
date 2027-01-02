import pytest
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.fixture
def built_resources() -> MulticlassClassificationArtifactResources:
    return MulticlassClassificationArtifactResources.build(
        class_names=["A", "B", "C"],
        true={0: "A", 1: "C"},
        predicted={0: "B", 1: "C"},
        probs={0: [0.3, 0.6, 0.1]},
    )


def test_build(built_resources: MulticlassClassificationArtifactResources) -> None:
    results = built_resources.classification_results
    assert built_resources.true_class_store.id_to_class_name == {0: "A", 1: "C"}
    assert results.id_to_predicted_class == {0: "B", 1: "C"}
    assert results.class_spec == built_resources.true_class_store.class_spec


def test_serialize(built_resources: MulticlassClassificationArtifactResources) -> None:
    assert built_resources.serialize() == {
        "0": {
            "true": "A",
            "predicted": "B",
            "probs": pytest.approx({"A": 0.3, "B": 0.6, "C": 0.1}),
        },
        "1": {"true": "C", "predicted": "C", "probs": {"A": 0, "B": 0, "C": 1}},
    }


def test_build_with_label_name() -> None:
    resources = MulticlassClassificationArtifactResources.build(
        class_names=["A", "B"], true={0: "A"}, predicted={0: "B"}, label_name="species"
    )
    assert resources.true_class_store.label_name == "species"
    assert resources.classification_results.label_name == "species"
