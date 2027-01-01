from collections.abc import Hashable, Mapping

import pytest
from artifact_core.binary_classification import BinaryClassSpec
from artifact_experiment.binary_classification._callback_resources import (
    BinaryClassificationCallbackResources,
)

TRUE: Mapping[Hashable, str] = {0: "yes", 1: "no"}
PREDICTED: Mapping[Hashable, str] = {0: "no", 1: "no"}
PROBS_POS: Mapping[Hashable, float] = {0: 0.25, 1: 0.125}


@pytest.mark.parametrize("probs_pos", [None, PROBS_POS])
@pytest.mark.parametrize("from_spec", [False, True])
def test_build_valid(probs_pos: Mapping[Hashable, float] | None, from_spec: bool) -> None:
    if from_spec:
        resources = BinaryClassificationCallbackResources.from_spec(
            class_spec=BinaryClassSpec(
                class_names=["no", "yes"], positive_class="yes", label_name="label"
            ),
            true=TRUE,
            predicted=PREDICTED,
            probs_pos=probs_pos,
        )
    else:
        resources = BinaryClassificationCallbackResources.build(
            class_names=["no", "yes"],
            positive_class="yes",
            true=TRUE,
            predicted=PREDICTED,
            probs_pos=probs_pos,
        )
    assert isinstance(resources, BinaryClassificationCallbackResources)
    artifact_resources = resources.artifact_resources
    assert dict(artifact_resources.true_class_store.id_to_class_name) == TRUE
    results = artifact_resources.classification_results
    assert dict(results.id_to_predicted_class) == PREDICTED
    if probs_pos is not None:
        assert dict(results.id_to_prob_pos) == pytest.approx(probs_pos)


def test_from_stores_valid() -> None:
    built = BinaryClassificationCallbackResources.build(
        class_names=["no", "yes"], positive_class="yes", true=TRUE, predicted=PREDICTED
    ).artifact_resources
    resources = BinaryClassificationCallbackResources.from_stores(
        true_class_store=built.true_class_store,
        classification_results=built.classification_results,
    )
    assert resources.artifact_resources.true_class_store is built.true_class_store
    assert resources.artifact_resources.classification_results is built.classification_results


def test_build_raises() -> None:
    with pytest.raises(ValueError):
        BinaryClassificationCallbackResources.build(
            class_names=["no", "yes"], positive_class="maybe", true=TRUE, predicted=PREDICTED
        )
