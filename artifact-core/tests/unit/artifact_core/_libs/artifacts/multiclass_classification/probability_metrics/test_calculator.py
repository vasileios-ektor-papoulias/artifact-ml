from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.probability_metrics.calculator import (
    MulticlassProbabilityMetricCalculator,
)


@pytest.mark.parametrize("k, expected", [(1, 3 / 4), (2, 1), (3, 1), (10, 1)])
def test_compute_top_k_accuracy(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
    k: int,
    expected: float,
) -> None:
    result = MulticlassProbabilityMetricCalculator.compute_top_k_accuracy(
        true=true, probs=probs, k=k
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("k, expected", [(1, 0), (2, 1)])
@pytest.mark.parametrize("class_idx", [0, 1])
def test_compute_top_k_accuracy_puts_equally_probable_classes_first(
    k: int, expected: float, class_idx: int
) -> None:
    result = MulticlassProbabilityMetricCalculator.compute_top_k_accuracy(
        true={0: class_idx}, probs={0: np.array([0.5, 0.5, 0.0])}, k=k
    )
    assert result == expected


def test_compute_top_k_accuracy_raises(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    with pytest.raises(ValueError, match="needs a k of at least 1, got 0"):
        MulticlassProbabilityMetricCalculator.compute_top_k_accuracy(true=true, probs=probs, k=0)


def test_compute_log_loss(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    result = MulticlassProbabilityMetricCalculator.compute_log_loss(true=true, probs=probs)
    assert result == pytest.approx(-np.log([0.7, 0.3, 0.5, 0.6]).mean())


def test_compute_log_loss_with_a_class_without_items() -> None:
    result = MulticlassProbabilityMetricCalculator.compute_log_loss(
        true={0: 0}, probs={0: np.array([0.5, 0.25, 0.25])}
    )
    assert result == pytest.approx(-np.log(0.5))


@pytest.mark.filterwarnings("error")
def test_compute_log_loss_of_probabilities_of_low_precision() -> None:
    result = MulticlassProbabilityMetricCalculator.compute_log_loss(
        true={0: 0}, probs={0: np.array([0.500001, 0.3, 0.2])}
    )
    assert result == pytest.approx(-np.log(0.5), abs=1e-5)
