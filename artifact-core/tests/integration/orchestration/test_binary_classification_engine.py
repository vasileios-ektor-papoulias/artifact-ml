from typing import Any

import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resource_specs.binary_classification.spec import BinaryClassSpec
from artifact_core.binary_classification import (
    BinaryClassificationArrays,
    BinaryClassificationEngine,
    BinaryClassificationScoreCollections,
    BinaryClassificationScores,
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


def test_produce_binary_classification_score_collection_with_hyperparams(
    resource_spec: BinaryClassSpecProtocol,
) -> None:
    engine = BinaryClassificationEngine.build(resource_spec=resource_spec)
    configured = engine.produce_binary_classification_score_collection(
        score_collection_type=BinaryClassificationScoreCollections.SCORE_MEANS, **LABELS
    )
    result = engine.produce_binary_classification_score_collection(
        score_collection_type=BinaryClassificationScoreCollections.SCORE_MEANS,
        **LABELS,
        hyperparams=ScoreStatsBySplitHyperparams(split_types=[BinarySampleSplit.POSITIVE]),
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
        array_type=BinaryClassificationArrays.CONFUSION_MATRIX,
        **LABELS,
        hyperparams=ConfusionMatrixHyperparams(normalization=normalization),
    )
    assert result.sum() == pytest.approx(expected_total)


def test_hyperparams_for_artifact_without_hyperparams(
    resource_spec: BinaryClassSpecProtocol,
) -> None:
    engine = BinaryClassificationEngine.build(resource_spec=resource_spec)
    # The annotation lets hyperparameters of another class past the checkers.
    hyperparams: Any = ScoreStatsBySplitHyperparams(split_types=[BinarySampleSplit.POSITIVE])
    with pytest.raises(TypeError, match="Artifact F1 takes hyperparams of type .*NoArtifact"):
        engine.produce_binary_classification_score(
            score_type=BinaryClassificationScores.F1, **LABELS, hyperparams=hyperparams
        )
    score = engine.produce_binary_classification_score(
        score_type=BinaryClassificationScores.F1, **LABELS
    )
    assert score == pytest.approx(0.8)
