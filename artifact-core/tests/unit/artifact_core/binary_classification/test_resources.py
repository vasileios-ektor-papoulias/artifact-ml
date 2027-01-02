from collections.abc import Hashable

import pytest
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources

TRUE: dict[Hashable, str] = {0: "positive", 1: "negative"}
PREDICTED: dict[Hashable, str] = {0: "negative", 1: "negative"}
PROBS_POS: dict[Hashable, float] = {0: 0.4, 1: 0.1}


@pytest.fixture
def built_resources() -> BinaryClassificationArtifactResources:
    return BinaryClassificationArtifactResources.build(
        class_names=["negative", "positive"],
        positive_class="positive",
        true=TRUE,
        predicted=PREDICTED,
        probs_pos=PROBS_POS,
    )


def test_build(built_resources: BinaryClassificationArtifactResources) -> None:
    results = built_resources.classification_results
    assert built_resources.true_class_store.id_to_class_name == TRUE
    assert results.id_to_predicted_class == PREDICTED
    assert results.id_to_prob_pos == pytest.approx(PROBS_POS)


def test_serialize(built_resources: BinaryClassificationArtifactResources) -> None:
    assert built_resources.serialize() == {
        "0": {"true": "positive", "predicted": "negative", "prob_pos": pytest.approx(0.4)},
        "1": {"true": "negative", "predicted": "negative", "prob_pos": pytest.approx(0.1)},
    }


def test_build_with_label_name() -> None:
    resources = BinaryClassificationArtifactResources.build(
        class_names=["negative", "positive"],
        positive_class="positive",
        true=TRUE,
        predicted=PREDICTED,
        label_name="churn",
    )
    assert resources.true_class_store.label_name == "churn"
    assert resources.classification_results.label_name == "churn"
