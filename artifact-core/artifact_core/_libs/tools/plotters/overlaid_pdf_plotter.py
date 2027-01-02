from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.plotters.density_drawer import DensityDrawer
from artifact_core._libs.tools.plotters.text_wrapper import TextWrapper


@dataclass(frozen=True)
class OverlaidPDFConfig:
    plot_color_a: str = "olive"
    plot_color_b: str = "crimson"
    gridline_color: str = "black"
    gridline_style: str = ":"
    minor_ax_grid_linewidth: float = 0.1
    major_ax_grid_linewidth: float = 1.0
    axis_font_size: str = "14"
    label_a: str = "A"
    label_b: str = "B"
    cts_density_enable_kde: bool = True
    cts_densitiy_alpha_a: float = 0.8
    cts_densitiy_alpha_b: float = 0.4
    xtick_minor_labelsize: float = 6.0
    xtick_major_labelsize: float = 8.0


class OverlaidPDFPlotter:
    @classmethod
    def plot_overlaid_pdf(
        cls,
        arr_pdf: Array,
        arr_curves: Array,
        feature_name: str | None = None,
        config: OverlaidPDFConfig = OverlaidPDFConfig(),
    ) -> Figure:
        title = cls._get_title(feature_name=feature_name)
        fig, ax = plt.subplots()
        plt.close(fig)
        DensityDrawer.draw_bins(
            ax=ax,
            arr_bins=ArrayStacker.select(arr_stacked=arr_pdf, number=0),
            color=config.plot_color_a,
            alpha=config.cts_densitiy_alpha_a,
            label=config.label_a,
        )
        if config.cts_density_enable_kde:
            DensityDrawer.draw_curve(
                ax=ax,
                arr_curve=ArrayStacker.select(arr_stacked=arr_curves, number=0),
                color=config.plot_color_a,
            )
        DensityDrawer.draw_bins(
            ax=ax,
            arr_bins=ArrayStacker.select(arr_stacked=arr_pdf, number=1),
            color=config.plot_color_b,
            alpha=config.cts_densitiy_alpha_b,
            label=config.label_b,
        )
        if config.cts_density_enable_kde:
            DensityDrawer.draw_curve(
                ax=ax,
                arr_curve=ArrayStacker.select(arr_stacked=arr_curves, number=1),
                color=config.plot_color_b,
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
        ax.tick_params(axis="both", which="minor", labelsize=config.xtick_minor_labelsize)
        ax.tick_params(axis="both", which="major", labelsize=config.xtick_major_labelsize)
        ax.set_axisbelow(b=True)
        ax.legend()
        # The name of a feature can hold a "$", which would start a formula.
        fig.suptitle(t=TextWrapper.wrap(text=title), parse_math=False)
        return fig

    @staticmethod
    def _get_title(feature_name: str | None = None) -> str:
        if feature_name is not None:
            return f"PDF Comparison: {feature_name}"
        return "PDF Comparison"
