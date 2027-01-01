from collections.abc import Hashable, Mapping

import numpy as np
from artifact_core._libs.artifacts.regression.distributions.calculator import (
    RegressionDistributionCalculator,
)
from artifact_core._libs.artifacts.regression.distributions.plotter import (
    RegressionDistributionPlotter,
)
from matplotlib.patches import Rectangle


def test_plot_residual_pdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
) -> None:
    fig = RegressionDistributionPlotter.plot_residual_pdf(true=true, predicted=predicted)
    arr_pdf = RegressionDistributionCalculator.compute_residual_pdf(true=true, predicted=predicted)
    bars = [bar for bar in fig.axes[0].patches if isinstance(bar, Rectangle)]
    np.testing.assert_allclose([bar.get_x() for bar in bars], arr_pdf[:, 1])
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_pdf[:, 3])
    assert fig.get_suptitle() == "PDF: Residual (true minus predicted)"


def test_plot_absolute_error_cdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
) -> None:
    fig = RegressionDistributionPlotter.plot_absolute_error_cdf(true=true, predicted=predicted)
    arr_cdf = RegressionDistributionCalculator.compute_absolute_error_cdf(
        true=true, predicted=predicted
    )
    np.testing.assert_array_equal(fig.axes[0].lines[0].get_xydata(), arr_cdf[:, 1:])
    assert fig.get_suptitle() == "CDF: Absolute error"


def test_plot_target_pdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
) -> None:
    fig = RegressionDistributionPlotter.plot_target_pdf(
        true=true, predicted=predicted, target_name="MaxHR"
    )
    arr_pdf = RegressionDistributionCalculator.compute_target_pdf(true=true, predicted=predicted)
    bars = [bar for bar in fig.axes[0].patches if isinstance(bar, Rectangle)]
    legend = fig.axes[0].get_legend()
    assert legend is not None
    np.testing.assert_allclose([bar.get_height() for bar in bars], arr_pdf[:, 3])
    assert [text.get_text() for text in legend.get_texts()] == ["True", "Predicted"]
    assert fig.get_suptitle() == "PDF Comparison: MaxHR"
