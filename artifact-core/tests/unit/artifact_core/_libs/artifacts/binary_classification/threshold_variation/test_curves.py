from collections.abc import Hashable

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveCalculator,
    ThresholdVariationCurveType,
)

from tests._support.binary_classification.sample_data import BinaryDataTuple


@pytest.mark.parametrize(
    "binary_data_dispatcher, curve_type, expected",
    [
        (
            "binary_data_mixed_equal",
            ThresholdVariationCurveType.ROC,
            np.array([[0, 0, np.inf], [0, 0.5, 0.9], [0.5, 0.5, 0.7], [0.5, 1, 0.3], [1, 1, 0.1]]),
        ),
        (
            "binary_data_mixed_equal",
            ThresholdVariationCurveType.PR,
            np.array(
                [[1, 0.5, 0.1], [1, 2 / 3, 0.3], [0.5, 0.5, 0.7], [0.5, 1, 0.9], [0, 1, np.inf]]
            ),
        ),
        (
            "binary_data_mixed_equal",
            ThresholdVariationCurveType.DET,
            np.array([[0.5, 0, 0.3], [0.5, 0.5, 0.7], [0, 0.5, 0.9]]),
        ),
        (
            "binary_data_mixed_equal",
            ThresholdVariationCurveType.RECALL_THRESHOLD,
            np.array([[0.9, 0.5], [0.7, 0.5], [0.3, 1], [0.1, 1]]),
        ),
        (
            "binary_data_mixed_equal",
            ThresholdVariationCurveType.PRECISION_THRESHOLD,
            np.array([[0.1, 0.5], [0.3, 2 / 3], [0.7, 0.5], [0.9, 1]]),
        ),
        (
            "binary_data_all_positive",
            ThresholdVariationCurveType.ROC,
            np.empty(shape=(0, 3)),
        ),
        (
            "binary_data_all_negative",
            ThresholdVariationCurveType.DET,
            np.empty(shape=(0, 3)),
        ),
        (
            "binary_data_all_negative",
            ThresholdVariationCurveType.RECALL_THRESHOLD,
            np.empty(shape=(0, 2)),
        ),
    ],
    indirect=["binary_data_dispatcher"],
)
def test_compute(
    binary_data_dispatcher: BinaryDataTuple,
    curve_type: ThresholdVariationCurveType,
    expected: Array,
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_dispatcher
    result = ThresholdVariationCurveCalculator.compute(
        curve_type=curve_type, true=id_to_is_pos, probs=id_to_prob_pos
    )
    np.testing.assert_allclose(result, expected)


def test_compute_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported curve type"):
        ThresholdVariationCurveCalculator.compute(
            curve_type="UNKNOWN",  # type: ignore[arg-type]  # an unsupported value on purpose
            true={0: True},
            probs={0: 0.5},
        )


def test_compute_multiple(binary_data_balanced: BinaryDataTuple) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    curve_types = [ThresholdVariationCurveType.DET, ThresholdVariationCurveType.ROC]
    result = ThresholdVariationCurveCalculator.compute_multiple(
        curve_types=curve_types, true=id_to_is_pos, probs=id_to_prob_pos
    )
    assert list(result) == curve_types
    for curve_type, array in result.items():
        expected = ThresholdVariationCurveCalculator.compute(
            curve_type=curve_type, true=id_to_is_pos, probs=id_to_prob_pos
        )
        np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize(
    "curve_type, idx_threshold",
    [
        (ThresholdVariationCurveType.ROC, 2),
        (ThresholdVariationCurveType.RECALL_THRESHOLD, 0),
        (ThresholdVariationCurveType.PR, 2),
        (ThresholdVariationCurveType.PRECISION_THRESHOLD, 0),
    ],
)
def test_compute_has_a_row_for_each_threshold(
    curve_type: ThresholdVariationCurveType, idx_threshold: int
) -> None:
    probs: dict[Hashable, float] = {0: 0.95, 1: 0.94, 2: 0.93, 3: 0.1, 4: 0.05}
    result = ThresholdVariationCurveCalculator.compute(
        curve_type=curve_type, true={0: True, 1: True, 2: True, 3: True, 4: False}, probs=probs
    )
    thresholds = result[:, idx_threshold]
    assert set(thresholds[np.isfinite(thresholds)]) == set(probs.values())
