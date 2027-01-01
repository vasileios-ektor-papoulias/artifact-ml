import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.tools.calculators.cdf_calculator import CDFCalculator
from artifact_core._libs.tools.plotters.cdf_plotter import CDFConfig, CDFPlotter
from matplotlib.figure import Figure


@pytest.mark.parametrize(
    "data, feature_name",
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], None),
        ([1.0, 2.0, 3.0, 4.0, 5.0], "my_feature"),
        ([5.0, 3.0, 1.0, 4.0, 2.0], "unsorted"),
        (list(range(100)), "large_data"),
    ],
)
def test_plot_cdf_returns_figure(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    data: list[float],
    feature_name: str | None,
) -> None:
    arr_cdf = CDFCalculator.compute(seq_samples=[pd.Series(data)])
    result = CDFPlotter.plot_cdf(arr_cdf=arr_cdf, feature_name=feature_name)
    assert isinstance(result, Figure)


@pytest.mark.parametrize(
    "feature_name, expected_title",
    [
        (None, "CDF"),
        ("my_feature", "CDF: my_feature"),
        ("test", "CDF: test"),
    ],
)
def test_plot_cdf_title(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    feature_name: str | None,
    expected_title: str,
) -> None:
    arr_cdf = CDFCalculator.compute(seq_samples=[pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])])
    result = CDFPlotter.plot_cdf(arr_cdf=arr_cdf, feature_name=feature_name)
    title_texts = [t.get_text() for t in result.texts]
    assert expected_title in title_texts


def test_plot_cdf_with_custom_config(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    arr_cdf = CDFCalculator.compute(seq_samples=[pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])])
    config = CDFConfig(plot_color="green", line_width=2.0, plot_marker="x")
    result = CDFPlotter.plot_cdf(arr_cdf=arr_cdf, config=config)
    assert isinstance(result, Figure)


def test_plot_cdf_has_one_line(set_agg_backend: None, close_all_figs_after_test: None) -> None:
    arr_cdf = CDFCalculator.compute(seq_samples=[pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])])
    result = CDFPlotter.plot_cdf(arr_cdf=arr_cdf)
    ax = result.axes[0]
    assert len(ax.lines) == 1
    np.testing.assert_allclose(np.asarray(ax.lines[0].get_xydata(), dtype=float), arr_cdf[:, 1:])
