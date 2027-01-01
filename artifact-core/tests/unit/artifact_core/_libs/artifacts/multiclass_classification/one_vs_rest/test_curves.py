from collections.abc import Callable, Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.curves import (
    OneVsRestCurveCalculator,
)


def test_compute_roc_curves(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    result = OneVsRestCurveCalculator.compute_roc_curves(
        true=true, probs=probs, class_names=["A", "B", "C"]
    )
    assert list(result) == ["A", "B", "C"]
    np.testing.assert_allclose(
        result["A"], [[0, 0, np.inf], [0, 0.5, 0.7], [0.5, 0.5, 0.4], [0.5, 1, 0.3], [1, 1, 0.2]]
    )
    np.testing.assert_allclose(
        result["B"], [[0, 0, np.inf], [1 / 3, 0, 0.6], [1 / 3, 1, 0.5], [1, 1, 0.2]]
    )


def test_compute_pr_curves(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    result = OneVsRestCurveCalculator.compute_pr_curves(
        true=true, probs=probs, class_names=["A", "B", "C"]
    )
    assert list(result) == ["A", "B", "C"]
    np.testing.assert_allclose(
        result["A"],
        [[1, 0.5, 0.2], [1, 2 / 3, 0.3], [0.5, 0.5, 0.4], [0.5, 1, 0.7], [0, 1, np.inf]],
    )
    np.testing.assert_allclose(
        result["B"], [[1, 1 / 4, 0.2], [1, 1 / 2, 0.5], [0, 0, 0.6], [0, 1, np.inf]]
    )


@pytest.mark.parametrize(
    "compute",
    [OneVsRestCurveCalculator.compute_roc_curves, OneVsRestCurveCalculator.compute_pr_curves],
)
def test_compute_curves_of_a_class_without_items(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
    compute: Callable[..., dict[str, Array]],
) -> None:
    result = compute(true=dict.fromkeys(true, 0) | {0: 1}, probs=probs, class_names=["A", "B", "C"])
    assert len(result["B"]) > 0
    assert result["C"].shape == (0, 3)
