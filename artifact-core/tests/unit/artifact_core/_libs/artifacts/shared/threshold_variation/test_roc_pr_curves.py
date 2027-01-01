from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_curves import (
    ROCPRCurveCalculator,
)


@pytest.mark.parametrize(
    "true, expected",
    [
        (
            {0: True, 1: True, 2: False, 3: False},
            np.array([[0, 0, np.inf], [0, 0.5, 0.9], [0.5, 0.5, 0.7], [0.5, 1, 0.3], [1, 1, 0.1]]),
        ),
        ({0: True, 1: True, 2: True, 3: True}, np.empty(shape=(0, 3))),
        ({0: False, 1: False, 2: False, 3: False}, np.empty(shape=(0, 3))),
    ],
)
def test_compute_roc(true: Mapping[Hashable, bool], expected: Array) -> None:
    result = ROCPRCurveCalculator.compute_roc(true=true, probs={0: 0.9, 1: 0.3, 2: 0.7, 3: 0.1})
    np.testing.assert_allclose(result, expected)


def test_compute_roc_has_a_row_for_each_threshold() -> None:
    result = ROCPRCurveCalculator.compute_roc(
        true={0: True, 1: True, 2: True, 3: False}, probs={0: 0.9, 1: 0.8, 2: 0.7, 3: 0.1}
    )
    np.testing.assert_allclose(result[:, 2], [np.inf, 0.9, 0.8, 0.7, 0.1])


def test_compute_pr() -> None:
    result = ROCPRCurveCalculator.compute_pr(
        true={0: True, 1: True, 2: False, 3: False}, probs={0: 0.9, 1: 0.3, 2: 0.7, 3: 0.1}
    )
    expected = [[1, 0.5, 0.1], [1, 2 / 3, 0.3], [0.5, 0.5, 0.7], [0.5, 1, 0.9], [0, 1, np.inf]]
    np.testing.assert_allclose(result, expected)
