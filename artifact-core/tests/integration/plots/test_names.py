from collections.abc import Callable

import pandas as pd
import pytest
from artifact_core._libs.tools.calculators.cdf_calculator import CDFCalculator
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from artifact_core._libs.tools.calculators.pmf_calculator import PMFCalculator
from artifact_core._libs.tools.plotters.cdf_plotter import CDFPlotter
from artifact_core._libs.tools.plotters.overlaid_cdf_plotter import OverlaidCDFPlotter
from artifact_core._libs.tools.plotters.overlaid_pdf_plotter import OverlaidPDFPlotter
from artifact_core._libs.tools.plotters.overlaid_pmf_plotter import OverlaidPMFPlotter
from artifact_core._libs.tools.plotters.pdf_plotter import PDFPlotter
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombinationConfig, PlotCombiner
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

SAMPLES = [pd.Series([1.0, 2.0, 4.0]), pd.Series([2.0, 3.0, 3.0])]
CATEGORIES = [r"$\low$", "$10-$20"]


def plot_cdf(name: str) -> Figure:
    return CDFPlotter.plot_cdf(
        arr_cdf=CDFCalculator.compute(seq_samples=SAMPLES), feature_name=name
    )


def plot_overlaid_cdf(name: str) -> Figure:
    return OverlaidCDFPlotter.plot_overlaid_cdf(
        arr_cdf=CDFCalculator.compute(seq_samples=SAMPLES), feature_name=name
    )


def plot_pdf(name: str) -> Figure:
    return PDFPlotter.plot_pdf(sr_data=SAMPLES[0], feature_name=name)


def plot_overlaid_pdf(name: str) -> Figure:
    return OverlaidPDFPlotter.plot_overlaid_pdf(
        arr_pdf=PDFCalculator.compute(seq_samples=SAMPLES, n_bins=5),
        arr_curves=PDFCalculator.compute_curves(seq_samples=SAMPLES),
        feature_name=name,
    )


def plot_overlaid_pmf(name: str) -> Figure:
    sr_categories = pd.Series(CATEGORIES)
    return OverlaidPMFPlotter.plot_overlaid_pmf(
        arr_pmf=PMFCalculator.compute(
            seq_samples=[sr_categories, sr_categories], unique_categories=CATEGORIES
        ),
        unique_categories=CATEGORIES,
        feature_name=name,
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
