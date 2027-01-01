from collections.abc import Hashable, Mapping

import pytest
from artifact_core.multiclass_classification import ClassSpec
from artifact_experiment.multiclass_classification._callback_resources import (
    MulticlassClassificationCallbackResources,
)

TRUE: Mapping[Hashable, str] = {0: "a", 1: "c"}
PREDICTED: Mapping[Hashable, str] = {0: "b", 1: "a"}
PROBS: Mapping[Hashable, list[float]] = {0: [0.25, 0.625, 0.125], 1: [0.5, 0.25, 0.25]}


@pytest.mark.parametrize("probs", [None, PROBS])
@pytest.mark.parametrize("from_spec", [False, True])
def test_build_valid(probs: Mapping[Hashable, list[float]] | None, from_spec: bool) -> None:
    if from_spec:
        resources = MulticlassClassificationCallbackResources.from_spec(
            class_spec=ClassSpec(class_names=["a", "b", "c"], label_name="label"),
            true=TRUE,
            predicted=PREDICTED,
            probs=probs,
        )
    else:
        resources = MulticlassClassificationCallbackResources.build(
            class_names=["a", "b", "c"],
            true=TRUE,
            predicted=PREDICTED,
            probs=probs,
        )
    assert isinstance(resources, MulticlassClassificationCallbackResources)
    artifact_resources = resources.artifact_resources
    assert dict(artifact_resources.true_class_store.id_to_class_name) == TRUE
    results = artifact_resources.classification_results
    assert dict(results.id_to_predicted_class) == PREDICTED
    if probs is not None:
        assert {key: list(value) for key, value in results.id_to_probs.items()} == probs


def test_from_stores_valid() -> None:
    built = MulticlassClassificationCallbackResources.build(
        class_names=["a", "b", "c"], true=TRUE, predicted=PREDICTED
    ).artifact_resources
    resources = MulticlassClassificationCallbackResources.from_stores(
        true_class_store=built.true_class_store,
        classification_results=built.classification_results,
    )
    assert resources.artifact_resources.true_class_store is built.true_class_store
    assert resources.artifact_resources.classification_results is built.classification_results


def test_build_raises() -> None:
    with pytest.raises(ValueError, match="Unknown class 'c'"):
        MulticlassClassificationCallbackResources.build(
            class_names=["a", "b"], true=TRUE, predicted=PREDICTED
        )
