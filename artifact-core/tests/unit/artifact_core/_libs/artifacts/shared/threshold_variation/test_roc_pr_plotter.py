from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_curves import (
    ROCPRCurveCalculator,
)
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_plotter import (
    ROCPRCurvePlotter,
)
from pytest_mock import MockerFixture


@pytest.fixture
def true() -> Mapping[Hashable, bool]:
    return {0: True, 1: True, 2: False, 3: False}


@pytest.fixture
def probs() -> Mapping[Hashable, float]:
    return {0: 0.9, 1: 0.3, 2: 0.7, 3: 0.1}


@pytest.fixture
def arr_curve() -> Array:
    return np.array([[0.1, 0.3, 0.9], [0.2, 0.7, 0.4]])


@pytest.mark.parametrize(
    "subject, expected_title",
    [
        (None, "Receiver Operator Characteristic (ROC) Curve"),
        ("A", "Receiver Operator Characteristic (ROC) Curve\nA"),
    ],
)
def test_plot_roc(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, bool],
    probs: Mapping[Hashable, float],
    arr_curve: Array,
    subject: str | None,
    expected_title: str,
) -> None:
    mocker.patch.object(
        target=ROCPRCurveCalculator, attribute="compute_roc", return_value=arr_curve
    )
    result = ROCPRCurvePlotter.plot_roc(true=true, probs=probs, subject=subject)
    ax = result.axes[0]
    np.testing.assert_allclose(np.asarray(ax.lines[0].get_xydata(), dtype=float), arr_curve[:, :2])
    assert ax.get_title() == expected_title
    legend = ax.get_legend()
    assert legend is not None
    assert legend.get_texts()[0].get_text() == "ROC (AUC=0.750)"


@pytest.mark.parametrize(
    "subject, expected_title",
    [(None, "Precision–Recall Curve"), ("A", "Precision–Recall Curve\nA")],
)
def test_plot_pr(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, bool],
    probs: Mapping[Hashable, float],
    arr_curve: Array,
    subject: str | None,
    expected_title: str,
) -> None:
    mocker.patch.object(target=ROCPRCurveCalculator, attribute="compute_pr", return_value=arr_curve)
    result = ROCPRCurvePlotter.plot_pr(true=true, probs=probs, subject=subject)
    ax = result.axes[0]
    np.testing.assert_allclose(np.asarray(ax.lines[0].get_xydata(), dtype=float), arr_curve[:, :2])
    assert ax.get_title() == expected_title
    legend = ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == [
        "PR (PR-AUC (AP)=0.833)",
        "Baseline (π=0.50)",
    ]


@pytest.mark.parametrize(
    "subject, expected_note",
    [
        (None, "needs both classes"),
        ("A", "Curve\nA\n(needs items of the class and of other classes)"),
    ],
)
def test_plot_roc_without_both_classes(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    probs: Mapping[Hashable, float],
    subject: str | None,
    expected_note: str,
) -> None:
    result = ROCPRCurvePlotter.plot_roc(
        true=dict.fromkeys(probs, False), probs=probs, subject=subject
    )
    ax = result.axes[0]
    assert len(ax.lines) == 0
    assert expected_note in ax.texts[0].get_text()
