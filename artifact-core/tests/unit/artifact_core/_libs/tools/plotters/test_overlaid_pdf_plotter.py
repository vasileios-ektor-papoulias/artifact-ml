import pandas as pd
import pytest
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from artifact_core._libs.tools.plotters.overlaid_pdf_plotter import (
    OverlaidPDFConfig,
    OverlaidPDFPlotter,
)
from matplotlib.figure import Figure


@pytest.mark.parametrize(
    "data_a, data_b, feature_name",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0, 6.0], None),
        ([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0, 6.0], "my_feature"),
        (list(range(50)), list(range(10, 60)), "comparison"),
    ],
)
def test_plot_overlaid_pdf_returns_figure(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    data_a: list[float],
    data_b: list[float],
    feature_name: str | None,
) -> None:
    arr_pdf = PDFCalculator.compute(seq_samples=[pd.Series(data_a), pd.Series(data_b)], n_bins=10)
    result = OverlaidPDFPlotter.plot_overlaid_pdf(arr_pdf=arr_pdf, feature_name=feature_name)
    assert isinstance(result, Figure)


@pytest.mark.parametrize(
    "feature_name, expected_title",
    [
        (None, "PDF Comparison"),
        ("my_feature", "PDF Comparison: my_feature"),
        ("test", "PDF Comparison: test"),
    ],
)
def test_plot_overlaid_pdf_title(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    feature_name: str | None,
    expected_title: str,
) -> None:
    arr_pdf = PDFCalculator.compute(
        seq_samples=[pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), pd.Series([2.0, 3.0, 4.0, 5.0, 6.0])],
        n_bins=10,
    )
    result = OverlaidPDFPlotter.plot_overlaid_pdf(arr_pdf=arr_pdf, feature_name=feature_name)
    title_texts = [t.get_text() for t in result.texts]
    assert expected_title in title_texts


def test_plot_overlaid_pdf_with_custom_config(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    arr_pdf = PDFCalculator.compute(
        seq_samples=[pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), pd.Series([2.0, 3.0, 4.0, 5.0, 6.0])],
        n_bins=10,
    )
    config = OverlaidPDFConfig(
        plot_color_a="blue",
        plot_color_b="orange",
        label_a="Dataset A",
        label_b="Dataset B",
    )
    result = OverlaidPDFPlotter.plot_overlaid_pdf(arr_pdf=arr_pdf, config=config)
    assert isinstance(result, Figure)


def test_plot_overlaid_pdf_has_legend(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    arr_pdf = PDFCalculator.compute(
        seq_samples=[pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), pd.Series([2.0, 3.0, 4.0, 5.0, 6.0])],
        n_bins=10,
    )
    result = OverlaidPDFPlotter.plot_overlaid_pdf(arr_pdf=arr_pdf)
    ax = result.axes[0]
    legend = ax.get_legend()
    assert legend is not None
