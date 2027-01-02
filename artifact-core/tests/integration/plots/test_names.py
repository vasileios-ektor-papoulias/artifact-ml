from collections.abc import Callable

import pytest
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombinationConfig, PlotCombiner
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from tests._support.plots import (
    plot_cdf,
    plot_overlaid_cdf,
    plot_overlaid_pdf,
    plot_overlaid_pmf,
    plot_pdf,
)

parametrize_plots = pytest.mark.parametrize(
    "plot", [plot_cdf, plot_overlaid_cdf, plot_pdf, plot_overlaid_pdf, plot_overlaid_pmf]
)


@parametrize_plots
def test_name_with_dollar_signs(plot: Callable[[str], Figure]) -> None:
    fig = plot(r"$\price$")
    FigureCanvasAgg(figure=fig).draw()
    assert r"$\price$" in fig.texts[0].get_text()


@parametrize_plots
def test_long_name_fits_the_figure(plot: Callable[[str], Figure]) -> None:
    fig = plot("the median price of the houses sold in each district of the city, in euros")
    FigureCanvasAgg(figure=fig).draw()
    for text in [fig.texts[0], fig.axes[0].xaxis.label]:
        extent = text.get_window_extent()
        assert extent.x0 >= 0
        assert extent.x1 <= fig.bbox.width


def test_combined_figures_with_dollar_signs_in_their_names() -> None:
    fig = PlotCombiner.combine(
        plots={r"$\price$": plot_cdf(name="price")},
        config=PlotCombinationConfig(include_fig_titles=True),
    )
    FigureCanvasAgg(figure=fig).draw()
    assert fig.axes[0].get_title() == r"$\price$"
