import pytest
from artifact_core._libs.artifacts.binary_classification.confusion.calculator import (
    NormalizedConfusionCalculator,
)
from artifact_core._libs.artifacts.binary_classification.confusion.plotter import (
    BinaryConfusionMatrixPlotter,
)
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.shared.confusion.plotter import (
    ConfusionMatrixPlotConfig,
    ConfusionMatrixPlotter,
)
from matplotlib.figure import Figure
from pytest_mock import MockerFixture

from tests._support.binary_classification.sample_data import BinaryDataTuple


@pytest.mark.parametrize("normalization", list(ConfusionMatrixNormalizationStrategy))
@pytest.mark.parametrize(
    "binary_data_dispatcher",
    ["binary_data_balanced", "binary_data_imbalanced"],
    indirect=True,
)
def test_plot(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_dispatcher: BinaryDataTuple,
    normalization: ConfusionMatrixNormalizationStrategy,
) -> None:
    id_to_is_pos, id_to_pred_pos, _ = binary_data_dispatcher
    spy_plotter = mocker.spy(obj=ConfusionMatrixPlotter, name="plot")
    spy_normalized = mocker.spy(
        obj=NormalizedConfusionCalculator, name="compute_normalized_confusion_matrix"
    )
    result = BinaryConfusionMatrixPlotter.plot(
        true=id_to_is_pos, predicted=id_to_pred_pos, normalization=normalization
    )
    assert isinstance(result, Figure)
    spy_normalized.assert_called_once()
    assert spy_plotter.call_args.kwargs["arr_cm"] is spy_normalized.spy_return
    assert spy_plotter.call_args.kwargs["normalization"] is normalization
    labels = [label.get_text() for label in result.axes[0].get_xticklabels()]
    assert labels == ["Positive (true)", "Negative (true)"]


@pytest.mark.parametrize(
    "normalization_types",
    [
        [ConfusionMatrixNormalizationStrategy.TRUE],
        [ConfusionMatrixNormalizationStrategy.TRUE, ConfusionMatrixNormalizationStrategy.ALL],
        list(ConfusionMatrixNormalizationStrategy),
    ],
)
@pytest.mark.parametrize(
    "binary_data_dispatcher",
    ["binary_data_balanced"],
    indirect=True,
)
def test_plot_multiple(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    binary_data_dispatcher: BinaryDataTuple,
    normalization_types: list[ConfusionMatrixNormalizationStrategy],
) -> None:
    id_to_is_pos, id_to_pred_pos, _ = binary_data_dispatcher
    spy_normalized = mocker.spy(
        obj=NormalizedConfusionCalculator, name="compute_normalized_confusion_matrix"
    )
    result = BinaryConfusionMatrixPlotter.plot_multiple(
        true=id_to_is_pos, predicted=id_to_pred_pos, normalization_types=normalization_types
    )
    assert set(result.keys()) == set(normalization_types)
    for _, fig in result.items():
        assert isinstance(fig, Figure)
    assert spy_normalized.call_count == len(normalization_types)


@pytest.mark.parametrize(
    "binary_data_dispatcher",
    ["binary_data_balanced"],
    indirect=True,
)
def test_plot_with_custom_config(
    set_agg_backend: None, close_all_figs_after_test: None, binary_data_dispatcher: BinaryDataTuple
) -> None:
    id_to_is_pos, id_to_pred_pos, _ = binary_data_dispatcher
    config = ConfusionMatrixPlotConfig(
        title="Custom Title",
        dpi=100,
        show_values=False,
    )
    result = BinaryConfusionMatrixPlotter.plot(
        true=id_to_is_pos,
        predicted=id_to_pred_pos,
        normalization=ConfusionMatrixNormalizationStrategy.NONE,
        config=config,
    )
    assert isinstance(result, Figure)
