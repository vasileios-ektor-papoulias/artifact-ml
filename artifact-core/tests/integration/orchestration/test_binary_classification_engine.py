from typing import Any

import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resource_specs.binary_classification.spec import BinaryClassSpec
from artifact_core.binary_classification import (
    BinaryClassificationArrayType,
    BinaryClassificationEngine,
    BinaryClassificationScoreCollectionType,
    BinaryClassificationScoreType,
)
from artifact_core.binary_classification.hyperparams import (
    BinarySampleSplit,
    ConfusionMatrixHyperparams,
    ConfusionMatrixNormalizationStrategy,
    ScoreStatsBySplitHyperparams,
)

LABELS: dict[str, Any] = {
    "true": {0: "positive", 1: "negative", 2: "positive", 3: "negative", 4: "positive"},
    "predicted": {0: "positive", 1: "negative", 2: "negative", 3: "negative", 4: "positive"},
    "probs_pos": {0: 0.9, 1: 0.2, 2: 0.4, 3: 0.1, 4: 0.8},
}


@pytest.fixture
def resource_spec() -> BinaryClassSpecProtocol:
    spec = BinaryClassSpec(
        class_names=["negative", "positive"], positive_class="positive", label_name="target"
    )
    return spec


@pytest.mark.parametrize(
    "score_collection_type",
    [BinaryClassificationScoreCollectionType.SCORE_MEANS, "SCORE_MEANS"],
)
@pytest.mark.parametrize(
    "hyperparams",
    [
        ScoreStatsBySplitHyperparams(split_types=[BinarySampleSplit.POSITIVE]),
        {"split_types": ["POSITIVE"]},
        {"split_types": [BinarySampleSplit.POSITIVE]},
    ],
)
def test_produce_binary_classification_score_collection_with_hyperparams(
    resource_spec: BinaryClassSpecProtocol,
    score_collection_type: BinaryClassificationScoreCollectionType | str,
    hyperparams: Any,
) -> None:
    engine = BinaryClassificationEngine.build(resource_spec=resource_spec)
    configured = engine.produce_binary_classification_score_collection(
        score_collection_type=score_collection_type, **LABELS
    )
    result = engine.produce_binary_classification_score_collection(
        score_collection_type=score_collection_type, **LABELS, hyperparams=hyperparams
    )
    assert set(result) == {"POSITIVE"}
    assert result["POSITIVE"] == pytest.approx(0.7)
    assert set(configured) > {"POSITIVE"}


@pytest.mark.parametrize(
    "normalization, expected_total",
    [
        (ConfusionMatrixNormalizationStrategy.NONE, 5),
        (ConfusionMatrixNormalizationStrategy.ALL, 1),
        (ConfusionMatrixNormalizationStrategy.TRUE, 2),
    ],
)
def test_produce_binary_classification_array_with_hyperparams(
    resource_spec: BinaryClassSpecProtocol,
    normalization: ConfusionMatrixNormalizationStrategy,
    expected_total: float,
) -> None:
    engine = BinaryClassificationEngine.build(resource_spec=resource_spec)
    result = engine.produce_binary_classification_array(
        array_type=BinaryClassificationArrayType.CONFUSION_MATRIX,
        **LABELS,
        hyperparams=ConfusionMatrixHyperparams(normalization=normalization),
    )
    assert result.sum() == pytest.approx(expected_total)


def test_hyperparams_for_artifact_without_hyperparams(
    resource_spec: BinaryClassSpecProtocol,
) -> None:
    engine = BinaryClassificationEngine.build(resource_spec=resource_spec)
    with pytest.raises(ValueError, match="Artifact F1 takes no hyperparams, got {'trim': 0.1}"):
        engine.produce_binary_classification_score(
            score_type="F1", **LABELS, hyperparams={"trim": 0.1}
        )
    assert engine.produce_binary_classification_score(
        score_type=BinaryClassificationScoreType.F1, **LABELS
    ) == pytest.approx(0.8)
