from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveCalculator,
    ThresholdVariationCurveType,
)
from artifact_core._libs.artifacts.binary_classification.threshold_variation.plotter import (
    ThresholdVariationCurvePlotter,
    ThresholdVariationCurvePlotterConfig,
)
from matplotlib.figure import Figure
from pytest_mock import MockerFixture

from tests._support.binary_classification.sample_data import BinaryDataTuple


@pytest.mark.parametrize(
    "binary_data_dispatcher, curve_type",
    [
        ("binary_data_balanced", ThresholdVariationCurveType.ROC),
        ("binary_data_balanced", ThresholdVariationCurveType.PR),
        ("binary_data_balanced", ThresholdVariationCurveType.DET),
        ("binary_data_balanced", ThresholdVariationCurveType.RECALL_THRESHOLD),
        ("binary_data_balanced", ThresholdVariationCurveType.PRECISION_THRESHOLD),
        ("binary_data_imbalanced", ThresholdVariationCurveType.ROC),
    ],
    indirect=["binary_data_dispatcher"],
)
def test_plot(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_dispatcher: BinaryDataTuple,
    curve_type: ThresholdVariationCurveType,
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_dispatcher
    spy_calculator = mocker.spy(obj=ThresholdVariationCurveCalculator, name="compute")
    result = ThresholdVariationCurvePlotter.plot(
        curve_type=curve_type, true=id_to_is_pos, probs=id_to_prob_pos
    )
    assert isinstance(result, Figure)
    spy_calculator.assert_called_once_with(
        curve_type=curve_type, true=id_to_is_pos, probs=id_to_prob_pos
    )


@pytest.mark.parametrize(
    "binary_data_dispatcher, curve_types",
    [
        ("binary_data_balanced", [ThresholdVariationCurveType.ROC]),
        ("binary_data_balanced", [ThresholdVariationCurveType.ROC, ThresholdVariationCurveType.PR]),
        ("binary_data_balanced", list(ThresholdVariationCurveType)),
    ],
    indirect=["binary_data_dispatcher"],
)
def test_plot_multiple(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_dispatcher: BinaryDataTuple,
    curve_types: list[ThresholdVariationCurveType],
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_dispatcher
    spy_plot = mocker.spy(obj=ThresholdVariationCurvePlotter, name="plot")
    result = ThresholdVariationCurvePlotter.plot_multiple(
        curve_types=curve_types, true=id_to_is_pos, probs=id_to_prob_pos
    )
    assert set(result.keys()) == set(curve_types)
    for fig in result.values():
        assert isinstance(fig, Figure)
    assert spy_plot.call_count == len(curve_types)


@pytest.mark.parametrize(
    "binary_data_dispatcher, curve_type",
    [
        ("binary_data_all_positive", ThresholdVariationCurveType.ROC),
        ("binary_data_all_positive", ThresholdVariationCurveType.DET),
        ("binary_data_all_negative", ThresholdVariationCurveType.ROC),
        ("binary_data_all_negative", ThresholdVariationCurveType.RECALL_THRESHOLD),
    ],
    indirect=["binary_data_dispatcher"],
)
def test_plot_single_class_returns_empty_fig(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_dispatcher: BinaryDataTuple,
    curve_type: ThresholdVariationCurveType,
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_dispatcher
    spy_empty_fig = mocker.spy(obj=ThresholdVariationCurvePlotter, name="_empty_fig")
    result = ThresholdVariationCurvePlotter.plot(
        curve_type=curve_type, true=id_to_is_pos, probs=id_to_prob_pos
    )
    assert isinstance(result, Figure)
    spy_empty_fig.assert_called_once()


@pytest.mark.parametrize("binary_data_dispatcher", ["binary_data_balanced"], indirect=True)
def test_plot_with_custom_config(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_dispatcher: BinaryDataTuple,
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_dispatcher
    config = ThresholdVariationCurvePlotterConfig(
        dpi=100, linewidth=3.0, color="red", show_baseline=False
    )
    spy_plot_roc = mocker.spy(obj=ThresholdVariationCurvePlotter, name="_plot_roc")
    result = ThresholdVariationCurvePlotter.plot(
        curve_type=ThresholdVariationCurveType.ROC,
        true=id_to_is_pos,
        probs=id_to_prob_pos,
        config=config,
    )
    assert isinstance(result, Figure)
    spy_plot_roc.assert_called_once()


def test_plot_raises_on_unknown_curve() -> None:
    with pytest.raises(ValueError, match="Unsupported curve type"):
        ThresholdVariationCurvePlotter.plot(
            curve_type="UNKNOWN",  # type: ignore
            true={0: True},
            probs={0: 0.5},
        )


def test_plot_precision_threshold_draws_the_precision_of_each_threshold(
    set_agg_backend, close_all_figs_after_test
) -> None:
    id_to_is_pos: Mapping[Hashable, bool] = {
        0: False,
        1: False,
        2: True,
        3: False,
        4: True,
        5: True,
    }
    id_to_prob_pos: Mapping[Hashable, float] = {0: 0.1, 1: 0.2, 2: 0.35, 3: 0.6, 4: 0.7, 5: 0.9}
    result = ThresholdVariationCurvePlotter.plot(
        curve_type=ThresholdVariationCurveType.PRECISION_THRESHOLD,
        true=id_to_is_pos,
        probs=id_to_prob_pos,
    )
    curve = result.axes[0].lines[0]
    np.testing.assert_allclose(
        np.asarray(curve.get_xdata(), dtype=float), [0.1, 0.2, 0.35, 0.6, 0.7, 0.9]
    )
    np.testing.assert_allclose(
        np.asarray(curve.get_ydata(), dtype=float), [3 / 6, 3 / 5, 3 / 4, 2 / 3, 1.0, 1.0]
    )


@pytest.mark.parametrize(
    "curve_type, arr_curve",
    [
        (ThresholdVariationCurveType.ROC, np.array([[0.1, 0.3, 0.9], [0.2, 0.7, 0.4]])),
        (ThresholdVariationCurveType.PR, np.array([[0.1, 0.3, 0.9], [0.2, 0.7, 0.4]])),
        (ThresholdVariationCurveType.DET, np.array([[0.1, 0.3, 0.9], [0.2, 0.7, 0.4]])),
        (ThresholdVariationCurveType.RECALL_THRESHOLD, np.array([[0.9, 0.3], [0.4, 0.7]])),
        (ThresholdVariationCurveType.PRECISION_THRESHOLD, np.array([[0.9, 0.3], [0.4, 0.7]])),
    ],
)
def test_plot_draws_the_array(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_balanced: BinaryDataTuple,
    curve_type: ThresholdVariationCurveType,
    arr_curve: Array,
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    mocker.patch.object(
        target=ThresholdVariationCurveCalculator, attribute="compute", return_value=arr_curve
    )
    result = ThresholdVariationCurvePlotter.plot(
        curve_type=curve_type, true=id_to_is_pos, probs=id_to_prob_pos
    )
    np.testing.assert_allclose(
        np.asarray(result.axes[0].lines[0].get_xydata(), dtype=float), arr_curve[:, :2]
    )


@pytest.mark.parametrize(
    "curve_type, expected_labels",
    [
        (ThresholdVariationCurveType.ROC, ["ROC (AUC=0.889)", "Baseline"]),
        (ThresholdVariationCurveType.PR, ["PR (PR-AUC (AP)=0.917)", "Baseline (π=0.50)"]),
        (ThresholdVariationCurveType.DET, ["DET", "Baseline"]),
        (ThresholdVariationCurveType.RECALL_THRESHOLD, ["Recall-Threshold", "Baseline"]),
        (
            ThresholdVariationCurveType.PRECISION_THRESHOLD,
            ["Precision-Threshold", "Baseline (π=0.50)"],
        ),
    ],
)
def test_plot_legend(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_balanced: BinaryDataTuple,
    curve_type: ThresholdVariationCurveType,
    expected_labels: list[str],
) -> None:
    id_to_is_pos, _, id_to_prob_pos = binary_data_balanced
    result = ThresholdVariationCurvePlotter.plot(
        curve_type=curve_type, true=id_to_is_pos, probs=id_to_prob_pos
    )
    legend = result.axes[0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == expected_labels
