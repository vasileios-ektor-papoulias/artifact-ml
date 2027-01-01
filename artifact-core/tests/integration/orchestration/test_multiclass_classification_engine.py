from typing import Any

import numpy as np
import pytest
from artifact_core.multiclass_classification import (
    ClassSpec,
    MulticlassClassificationArrayCollections,
    MulticlassClassificationArrays,
    MulticlassClassificationEngine,
    MulticlassClassificationScoreCollections,
    MulticlassClassificationScores,
)
from artifact_core.multiclass_classification.hyperparams import (
    ClassAverage,
    ClassAverageHyperparams,
    ConfusionMatrixHyperparams,
    ConfusionMatrixNormalizationStrategy,
    TopKAccuracyHyperparams,
)

LABELS: dict[str, Any] = {
    "true": {0: "a", 1: "a", 2: "b", 3: "c"},
    "predicted": {0: "a", 1: "b", 2: "b", 3: "b"},
    "probs": {
        0: [0.7, 0.2, 0.1],
        1: [0.3, 0.6, 0.1],
        2: [0.2, 0.5, 0.3],
        3: [0.1, 0.6, 0.3],
    },
}
LABELS_WITHOUT_C: dict[str, Any] = LABELS | {"true": {0: "a", 1: "a", 2: "b", 3: "b"}}


@pytest.fixture
def engine() -> MulticlassClassificationEngine:
    return MulticlassClassificationEngine.build(
        resource_spec=ClassSpec(class_names=["a", "b", "c"], label_name="target")
    )


@pytest.mark.parametrize(
    "hyperparams, expected",
    [
        (None, 4 / 9),
        (ClassAverageHyperparams(average=ClassAverage.MACRO), 4 / 9),
        (ClassAverageHyperparams(average=ClassAverage.WEIGHTED), 7 / 12),
        (ClassAverageHyperparams(average=ClassAverage.MICRO), 1 / 2),
    ],
)
def test_produce_multiclass_classification_score_with_average(
    engine: MulticlassClassificationEngine,
    hyperparams: ClassAverageHyperparams | None,
    expected: float,
) -> None:
    score = engine.produce_multiclass_classification_score(
        score_type=MulticlassClassificationScores.PRECISION, **LABELS, hyperparams=hyperparams
    )
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("k, expected", [(1, 1 / 2), (2, 1)])
def test_produce_multiclass_classification_score_with_k(
    engine: MulticlassClassificationEngine, k: int, expected: float
) -> None:
    score = engine.produce_multiclass_classification_score(
        score_type=MulticlassClassificationScores.TOP_K_ACCURACY,
        **LABELS,
        hyperparams=TopKAccuracyHyperparams(k=k),
    )
    assert score == expected


@pytest.mark.parametrize(
    "normalization, expected_total",
    [
        (ConfusionMatrixNormalizationStrategy.NONE, 4),
        (ConfusionMatrixNormalizationStrategy.ALL, 1),
        (ConfusionMatrixNormalizationStrategy.TRUE, 3),
        (ConfusionMatrixNormalizationStrategy.PRED, 2),
    ],
)
def test_produce_multiclass_classification_array_with_hyperparams(
    engine: MulticlassClassificationEngine,
    normalization: ConfusionMatrixNormalizationStrategy,
    expected_total: float,
) -> None:
    result = engine.produce_multiclass_classification_array(
        array_type=MulticlassClassificationArrays.CONFUSION_MATRIX,
        **LABELS,
        hyperparams=ConfusionMatrixHyperparams(normalization=normalization),
    )
    assert result.sum() == pytest.approx(expected_total)


def test_class_without_items(engine: MulticlassClassificationEngine) -> None:
    roc_auc = engine.produce_multiclass_classification_score(
        score_type=MulticlassClassificationScores.ROC_AUC, **LABELS_WITHOUT_C
    )
    roc_auc_by_class = engine.produce_multiclass_classification_score_collection(
        score_collection_type=MulticlassClassificationScoreCollections.ROC_AUC_BY_CLASS,
        **LABELS_WITHOUT_C,
    )
    roc_curves = engine.produce_multiclass_classification_array_collection(
        array_collection_type=MulticlassClassificationArrayCollections.ROC_CURVES,
        **LABELS_WITHOUT_C,
    )
    assert np.isnan(roc_auc)
    assert roc_auc_by_class == pytest.approx({"a": 1, "b": 5 / 8, "c": np.nan}, nan_ok=True)
    assert roc_curves["c"].shape == (0, 3)


def test_without_probabilities(engine: MulticlassClassificationEngine) -> None:
    score = engine.produce_multiclass_classification_score(
        score_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_MEAN,
        true=LABELS["true"],
        predicted=LABELS["predicted"],
    )
    assert score == pytest.approx(1 / 2)
