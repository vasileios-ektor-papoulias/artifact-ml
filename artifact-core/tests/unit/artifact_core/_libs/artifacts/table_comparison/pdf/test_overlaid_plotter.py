import pandas as pd
import pytest
from artifact_core._libs.artifacts.table_comparison.pdf.calculator import TabularPDFCalculator
from artifact_core._libs.artifacts.table_comparison.pdf.overlaid_plotter import (
    TabularOverlaidPDFPlotter,
)
from artifact_core._libs.tools.plotters.overlaid_pdf_plotter import OverlaidPDFPlotter
from artifact_core._libs.tools.plotters.overlaid_pmf_plotter import OverlaidPMFPlotter
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombiner
from matplotlib.figure import Figure
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "df_pair_dispatcher, cat_unique_map, features_order, cts_features, cat_features, "
    + "expected_plot_count, expected_pdf_calls, expected_pmf_calls",
    [
        (
            ("df_small_real", "df_small_synthetic"),
            {"cat_1": ["A", "B", "C"], "cat_2": ["X", "Y", "Z"]},
            ["cts_1", "cts_2", "cat_1", "cat_2"],
            ["cts_1", "cts_2"],
            ["cat_1", "cat_2"],
            4,
            2,
            2,
        ),
        (
            ("df_small_real", "df_small_synthetic"),
            {},
            ["cts_1"],
            ["cts_1"],
            [],
            1,
            1,
            0,
        ),
        (
            ("df_small_real", "df_small_synthetic"),
            {"cat_1": ["A", "B", "C"], "cat_2": ["X", "Y", "Z"]},
            ["cat_1", "cat_2"],
            [],
            ["cat_1", "cat_2"],
            2,
            0,
            2,
        ),
        (
            ("df_small_real", "df_small_synthetic"),
            {},
            [],
            [],
            [],
            0,
            0,
            0,
        ),
    ],
    indirect=["df_pair_dispatcher"],
)
def test_get_overlaid_pdf_plot_collection(
    mocker: MockerFixture,
    set_agg_backend,
    close_all_figs_after_test,
    df_pair_dispatcher: tuple[pd.DataFrame, pd.DataFrame],
    cat_unique_map: dict[str, list[str]],
    features_order: list[str],
    cts_features: list[str],
    cat_features: list[str],
    expected_plot_count: int,
    expected_pdf_calls: int,
    expected_pmf_calls: int,
) -> None:
    spy_calculator = mocker.spy(obj=TabularPDFCalculator, name="compute_collection")
    spy_curves = mocker.spy(obj=TabularPDFCalculator, name="compute_curves")
    spy_pdf = mocker.spy(obj=OverlaidPDFPlotter, name="plot_overlaid_pdf")
    spy_pmf = mocker.spy(obj=OverlaidPMFPlotter, name="plot_overlaid_pmf")
    df_real, df_synthetic = df_pair_dispatcher
    result = TabularOverlaidPDFPlotter.get_overlaid_pdf_plot_collection(
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
        features_order=features_order,
        cts_features=cts_features,
        cat_features=cat_features,
        cat_unique_map=cat_unique_map,
    )
    assert isinstance(result, dict)
    assert len(result) == expected_plot_count
    assert spy_pdf.call_count == expected_pdf_calls
    assert spy_pmf.call_count == expected_pmf_calls
    for call in spy_pdf.call_args_list:
        feature = call.kwargs["feature_name"]
        assert call.kwargs["arr_pdf"] is spy_calculator.spy_return[feature]
        assert call.kwargs["arr_curves"] is spy_curves.spy_return[feature]
    for call in spy_pmf.call_args_list:
        feature = call.kwargs["feature_name"]
        assert call.kwargs["arr_pmf"] is spy_calculator.spy_return[feature]

    for feature, fig in result.items():
        assert isinstance(fig, Figure)
        assert fig.get_axes()
        title_text = fig.texts[0].get_text() if fig.texts else ""
        expected_title = (
            f"PMF Comparison: {feature}"
            if feature in cat_features
            else f"PDF Comparison: {feature}"
        )
        assert title_text == expected_title


@pytest.mark.parametrize(
    "df_pair_dispatcher, cat_unique_map, features_order, cts_features, cat_features, "
    + "expected_axes_count",
    [
        (
            ("df_small_real", "df_small_synthetic"),
            {"cat_1": ["A", "B", "C"], "cat_2": ["X", "Y", "Z"]},
            ["cts_1", "cts_2", "cat_1", "cat_2"],
            ["cts_1", "cts_2"],
            ["cat_1", "cat_2"],
            6,
        ),
        (
            ("df_small_real", "df_small_synthetic"),
            {},
            ["cts_1"],
            ["cts_1"],
            [],
            3,
        ),
        (
            ("df_small_real", "df_small_synthetic"),
            {"cat_1": ["A", "B", "C"], "cat_2": ["X", "Y", "Z"]},
            ["cat_1", "cat_2"],
            [],
            ["cat_1", "cat_2"],
            3,
        ),
        (
            ("df_small_real", "df_small_synthetic"),
            {},
            [],
            [],
            [],
            0,
        ),
    ],
    indirect=["df_pair_dispatcher"],
)
def test_get_overlaid_pdf_plot(
    mocker: MockerFixture,
    set_agg_backend,
    close_all_figs_after_test,
    df_pair_dispatcher: tuple[pd.DataFrame, pd.DataFrame],
    cat_unique_map: dict[str, list[str]],
    features_order: list[str],
    cts_features: list[str],
    cat_features: list[str],
    expected_axes_count: int,
) -> None:
    spy_combiner = mocker.spy(obj=PlotCombiner, name="combine")
    df_real, df_synthetic = df_pair_dispatcher
    result = TabularOverlaidPDFPlotter.get_overlaid_pdf_plot(
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
        features_order=features_order,
        cts_features=cts_features,
        cat_features=cat_features,
        cat_unique_map=cat_unique_map,
    )
    assert isinstance(result, Figure)
    spy_combiner.assert_called_once()
    assert len(spy_combiner.call_args.kwargs["plots"]) == len(features_order)
    if expected_axes_count > 0:
        assert len(result.axes) == expected_axes_count
        assert result.texts
        assert "Probability Density Function Comparison" in result.texts[0].get_text()
    else:
        assert len(result.axes) == 0


def test_get_overlaid_pdf_plot_collection_skips_untyped_features(
    df_small_real: pd.DataFrame, df_small_synthetic: pd.DataFrame
) -> None:
    plots = TabularOverlaidPDFPlotter.get_overlaid_pdf_plot_collection(
        dataset_real=df_small_real,
        dataset_synthetic=df_small_synthetic,
        features_order=["cts_1", "cts_2"],
        cts_features=["cts_1"],
        cat_features=[],
        cat_unique_map={},
    )
    assert list(plots) == ["cts_1"]
