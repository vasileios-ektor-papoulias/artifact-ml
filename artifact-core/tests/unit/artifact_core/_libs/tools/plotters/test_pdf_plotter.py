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


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_plot_pdf_leaves_out_values_that_are_not_finite(
    set_agg_backend: None, close_all_figs_after_test: None, value: float
) -> None:
    result = PDFPlotter.plot_pdf(sr_data=pd.Series([1.0, 2.0, value, 4.0, 5.0]))
    expected = PDFPlotter.plot_pdf(sr_data=pd.Series([1.0, 2.0, 4.0, 5.0]))
    np.testing.assert_array_equal(
        np.asarray(result.axes[0].lines[0].get_xydata(), dtype=float),
        np.asarray(expected.axes[0].lines[0].get_xydata(), dtype=float),
    )


@pytest.mark.parametrize("enable_kde, expected_samples_of_curve", [(True, 1), (False, 0)])
def test_plot_pdf_calculates_what_it_draws(
    mocker: MockerFixture,
    set_agg_backend: None,
    close_all_figs_after_test: None,
    enable_kde: bool,
    expected_samples_of_curve: int,
) -> None:
    spy_bins = mocker.spy(obj=PDFCalculator, name="compute_bins")
    spy_curves = mocker.spy(obj=PDFCalculator, name="compute_curves")
    sr_data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    config = PDFConfig(cts_density_n_bins=7, cts_density_enable_kde=enable_kde)
    PDFPlotter.plot_pdf(sr_data=sr_data, config=config)
    assert spy_bins.call_args.kwargs["n_bins"] == 7
    assert len(spy_curves.call_args.kwargs["seq_samples"]) == expected_samples_of_curve


@pytest.mark.parametrize("enable_kde, expected_n_lines", [(True, 1), (False, 0)])
def test_plot_arr_pdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    enable_kde: bool,
    expected_n_lines: int,
) -> None:
    arr_pdf = np.array([[0, 0, 1, 0.1, 0.2], [0, 1, 2, 0.7, 0.5], [0, 2, 3, 0.2, 0.2]])
    arr_curves = np.array([[0, 0, 0.1], [0, 1.5, 0.6], [0, 3, 0.2]])
    result = PDFPlotter.plot_arr_pdf(
        arr_pdf=arr_pdf,
        arr_curves=arr_curves,
        feature_name="my_feature",
        config=PDFConfig(cts_density_enable_kde=enable_kde),
    )
    ax = result.axes[0]
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    np.testing.assert_allclose([bar.get_x() for bar in bars], arr_pdf[:, 1])
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_pdf[:, 3])
    assert len(ax.lines) == expected_n_lines
    for line in ax.lines:
        np.testing.assert_allclose(np.asarray(line.get_xydata(), dtype=float), arr_curves[:, 1:])
    assert "PDF: my_feature" in [text.get_text() for text in result.texts]
