from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.confusion.calculator import (
    MulticlassConfusionCalculator,
)
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)

ARR_COUNTS = np.array([[2, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]])


@pytest.mark.parametrize(
    "normalization, expected",
    [
        (ConfusionMatrixNormalizationStrategy.NONE, ARR_COUNTS),
        (ConfusionMatrixNormalizationStrategy.ALL, ARR_COUNTS / 6),
        (ConfusionMatrixNormalizationStrategy.TRUE, ARR_COUNTS / [[3], [2], [1], [1]]),
        (ConfusionMatrixNormalizationStrategy.PRED, ARR_COUNTS / [2, 2, 2, 1]),
    ],
)
def test_compute(
    true: Mapping[Hashable, int],
    predicted: Mapping[Hashable, int],
    normalization: ConfusionMatrixNormalizationStrategy,
    expected: Array,
) -> None:
    result = MulticlassConfusionCalculator.compute(
        true=true, predicted=predicted, n_classes=4, normalization=normalization
    )
    np.testing.assert_allclose(result, expected)


def test_compute_multiple(
    true: Mapping[Hashable, int],
    predicted: Mapping[Hashable, int],
) -> None:
    normalization_types = [
        ConfusionMatrixNormalizationStrategy.ALL,
        ConfusionMatrixNormalizationStrategy.NONE,
    ]
    result = MulticlassConfusionCalculator.compute_multiple(
        true=true, predicted=predicted, n_classes=4, normalization_types=normalization_types
    )
    assert list(result) == normalization_types
    np.testing.assert_allclose(result[ConfusionMatrixNormalizationStrategy.ALL], ARR_COUNTS / 6)
    np.testing.assert_allclose(result[ConfusionMatrixNormalizationStrategy.NONE], ARR_COUNTS)
