from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from artifact_core._libs.tools.plotters.density_drawer import DensityDrawer


@dataclass(frozen=True)
class PDFConfig:
    plot_color: str = "olive"
    gridline_color: str = "black"
    gridline_style: str = ":"
    axis_font_size: str = "14"
    minor_ax_grid_linewidth: float = 0.1
    major_ax_grid_linewidth: float = 1.0
    cts_density_n_bins: int = 50
    cts_density_enable_kde: bool = True
    cts_densitiy_alpha: float = 0.7


class PDFPlotter:
    _min_curve_bins = 200

    @classmethod
    def plot_pdf(
        cls, sr_data: pd.Series, feature_name: str | None = None, config: PDFConfig = PDFConfig()
    ) -> Figure:
        arr_pdf = PDFCalculator.compute(seq_samples=[sr_data], n_bins=config.cts_density_n_bins)
        # A few wide bins are too coarse for the smoothed density.
        arr_curve = PDFCalculator.compute(
            seq_samples=[sr_data], n_bins=max(config.cts_density_n_bins, cls._min_curve_bins)
        )
        return cls._plot(
            arr_pdf=arr_pdf, arr_curve=arr_curve, feature_name=feature_name, config=config
        )

    @classmethod
    def plot_arr_pdf(
        cls, arr_pdf: Array, feature_name: str | None = None, config: PDFConfig = PDFConfig()
    ) -> Figure:
        return cls._plot(
            arr_pdf=arr_pdf, arr_curve=arr_pdf, feature_name=feature_name, config=config
        )

    @classmethod
    def _plot(
        cls, arr_pdf: Array, arr_curve: Array, feature_name: str | None, config: PDFConfig
    ) -> Figure:
        title = cls._get_title(feature_name=feature_name)
        fig, ax = plt.subplots()
        plt.close(fig)
        DensityDrawer.draw_bins(
            ax=ax,
            arr_bins=ArrayStacker.select(arr_stacked=arr_pdf, number=0),
            color=config.plot_color,
            alpha=config.cts_densitiy_alpha,
        )
        if config.cts_density_enable_kde:
            DensityDrawer.draw_curve(
                ax=ax,
                arr_curve=ArrayStacker.select(arr_stacked=arr_curve, number=0),
                color=config.plot_color,
            )
        ax.grid(
            visible=True,
            which="minor",
            linestyle=config.gridline_style,
            linewidth=config.minor_ax_grid_linewidth,
            color=config.gridline_color,
        )
        ax.grid(
            visible=True,
            which="major",
            linestyle=config.gridline_style,
            linewidth=config.major_ax_grid_linewidth,
            color=config.gridline_color,
        )
        ax.set_xlabel(xlabel="Values", fontsize=config.axis_font_size)
        ax.set_ylabel(ylabel="Probability Density", fontsize=config.axis_font_size)
        ax.set_axisbelow(b=True)
        fig.suptitle(t=title)
        return fig

    @staticmethod
    def _get_title(feature_name: str | None = None) -> str:
        if feature_name is not None:
            return f"PDF: {feature_name}"
        return "PDF"
