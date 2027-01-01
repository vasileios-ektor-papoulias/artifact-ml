import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from artifact_core._libs.tools.plotters.pdf_plotter import PDFConfig, PDFPlotter
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "data, feature_name",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], None),
        ([1.0, 2.0, 3.0, 4.0, 5.0], "my_feature"),
        ([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], "repeated_values"),
        (list(range(100)), "large_data"),
    ],
)
def test_plot_pdf_returns_figure(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    data: list[float],
    feature_name: str | None,
) -> None:
    sr_data = pd.Series(data)
    result = PDFPlotter.plot_pdf(sr_data=sr_data, feature_name=feature_name)
    assert isinstance(result, Figure)


@pytest.mark.parametrize(
    "feature_name, expected_title",
    [
        (None, "PDF"),
        ("my_feature", "PDF: my_feature"),
        ("test", "PDF: test"),
    ],
)
def test_plot_pdf_title(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    feature_name: str | None,
    expected_title: str,
) -> None:
    sr_data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = PDFPlotter.plot_pdf(sr_data=sr_data, feature_name=feature_name)
    title_texts = [t.get_text() for t in result.texts]
    assert expected_title in title_texts


def test_plot_pdf_with_custom_config(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    sr_data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    config = PDFConfig(
        plot_color="red",
        cts_density_n_bins=10,
        cts_density_enable_kde=False,
    )
    result = PDFPlotter.plot_pdf(sr_data=sr_data, config=config)
    assert isinstance(result, Figure)


def test_plot_pdf_with_nan_values(set_agg_backend: None, close_all_figs_after_test: None) -> None:
    sr_data = pd.Series([1.0, 2.0, float("nan"), 4.0, 5.0])
    result = PDFPlotter.plot_pdf(sr_data=sr_data, feature_name="with_nan")
    assert isinstance(result, Figure)


@pytest.mark.parametrize("n_bins, expected_n_bins_of_curve", [(10, 200), (300, 300)])
def test_plot_pdf_calculates_the_curve_with_enough_bins(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    n_bins: int,
    expected_n_bins_of_curve: int,
) -> None:
    spy_compute = mocker.spy(obj=PDFCalculator, name="compute")
    sr_data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    PDFPlotter.plot_pdf(sr_data=sr_data, config=PDFConfig(cts_density_n_bins=n_bins))
    assert [call.kwargs["n_bins"] for call in spy_compute.call_args_list] == [
        n_bins,
        expected_n_bins_of_curve,
    ]


@pytest.mark.parametrize("enable_kde, expected_n_lines", [(True, 1), (False, 0)])
def test_plot_arr_pdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    enable_kde: bool,
    expected_n_lines: int,
) -> None:
    arr_pdf = np.array([[0, 0, 1, 0.1, 0.2], [0, 1, 2, 0.7, 0.5], [0, 2, 3, 0.2, 0.2]])
    result = PDFPlotter.plot_arr_pdf(
        arr_pdf=arr_pdf,
        feature_name="my_feature",
        config=PDFConfig(cts_density_enable_kde=enable_kde),
    )
    ax = result.axes[0]
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    np.testing.assert_allclose([bar.get_x() for bar in bars], arr_pdf[:, 1])
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_pdf[:, 3])
    assert len(ax.lines) == expected_n_lines
    assert "PDF: my_feature" in [text.get_text() for text in result.texts]
