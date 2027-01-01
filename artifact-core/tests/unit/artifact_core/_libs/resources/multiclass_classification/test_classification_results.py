from collections.abc import Sequence

import numpy as np
import pytest
from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)


@pytest.mark.parametrize("label_name, expected_label_name", [(None, "label"), ("kind", "kind")])
def test_build(label_name: str | None, expected_label_name: str) -> None:
    results = MulticlassClassificationResults.build(
        class_names=["A", "B", "C"],
        id_to_class={"x": "C"},
        id_to_probs={"x": [0.1, 0.2, 0.7]},
        label_name=label_name,
    )
    assert results.class_spec == ClassSpec(
        class_names=["A", "B", "C"], label_name=expected_label_name
    )
    assert results.id_to_predicted_class == {"x": "C"}
    np.testing.assert_allclose(results.get_probs(identifier="x"), [0.1, 0.2, 0.7])


def test_from_spec() -> None:
    class_spec = ClassSpec(class_names=["A", "B", "C"])
    results = MulticlassClassificationResults.from_spec(
        class_spec=class_spec,
        id_to_class={0: "B", 1: "A"},
        id_to_probs={0: np.array([0.3, 0.4, 0.3])},
    )
    assert results.pred_store.class_spec is class_spec
    assert results.distn_store.class_spec is class_spec
    assert results.id_to_predicted_class_idx == {0: 1, 1: 0}
    np.testing.assert_allclose(results.get_probs(identifier=0), [0.3, 0.4, 0.3])
    np.testing.assert_allclose(results.get_probs(identifier=1), [1, 0, 0])


def test_from_spec_without_probabilities() -> None:
    results = MulticlassClassificationResults.from_spec(
        class_spec=ClassSpec(class_names=["A", "B", "C"]), id_to_class={0: "B"}
    )
    np.testing.assert_allclose(results.get_probs(identifier=0), [0, 1, 0])


def test_from_spec_raises() -> None:
    with pytest.raises(ValueError, match=r"items without a predicted class: \[1\]"):
        MulticlassClassificationResults.from_spec(
            class_spec=ClassSpec(class_names=["A", "B", "C"]),
            id_to_class={0: "B"},
            id_to_probs={1: [0.3, 0.4, 0.3]},
        )


@pytest.mark.parametrize(
    "predicted_class, probs, expected_message",
    [
        ("D", [0.1, 0.2, 0.7], "Unknown class 'D'"),
        ("A", [0.1, 0.2, 0.8], "must sum to 1"),
        ("A", [0.5, 0.5], r"Vector must be shape \(3,\)"),
        ("A", [-0.1, 0.4, 0.7], "must be non-negative"),
    ],
)
def test_set_single_with_probs_raises(
    predicted_class: str, probs: Sequence[float], expected_message: str
) -> None:
    results = MulticlassClassificationResults.from_spec(
        class_spec=ClassSpec(class_names=["A", "B", "C"]), id_to_class={0: "B"}
    )
    with pytest.raises(ValueError, match=expected_message):
        results.set_single_with_probs(identifier=1, predicted_class=predicted_class, probs=probs)
