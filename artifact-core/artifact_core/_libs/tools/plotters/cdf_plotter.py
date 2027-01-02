from dataclasses import dataclass

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.plotters.text_wrapper import TextWrapper


@dataclass(frozen=True)
class CDFConfig:
    plot_color: str = "olive"
    plot_marker_size: float = 5.0
    plot_marker_edge_width: float = 1.0
    line_width: float = 5.0
    line_alpha: float = 0.5
    plot_marker: str = "o"
    line_style: str = "-"
    gridline_color: str = "black"
    gridline_style: str = ":"
    minor_ax_grid_linewidth: float = 0.1
    major_ax_grid_linewidth: float = 1.0
    axis_font_size: str = "14"


class CDFPlotter:
    _ylabel = "Normalized Cumulative Sum"

    @classmethod
    def plot_cdf(
        cls, arr_cdf: Array, feature_name: str | None = None, config: CDFConfig = CDFConfig()
    ) -> Figure:
        title = cls._get_title(feature_name=feature_name)
        x, y = ArrayStacker.select(arr_stacked=arr_cdf, number=0).T
        fig, ax = plt.subplots()
        plt.close(fig)
        ax.plot(
            x,
            y,
            marker=config.plot_marker,
            markersize=config.plot_marker_size,
            markeredgewidth=config.plot_marker_edge_width,
            linestyle=config.line_style,
            linewidth=config.line_width,
            alpha=config.line_alpha,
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
        ax.tick_params(axis="both", which="major", labelsize=8)
        ax.tick_params(axis="both", which="minor", labelsize=6)
        ax.set_xlabel(xlabel="Values", size=config.axis_font_size)
        ax.set_ylabel(ylabel=cls._ylabel, size=config.axis_font_size)
        ax.set_axisbelow(b=True)
        # The name of a feature can hold a "$", which would start a formula.
        fig.suptitle(t=TextWrapper.wrap(text=title), parse_math=False)
        return fig

    @staticmethod
    def _get_title(feature_name: str | None = None) -> str:
        if feature_name is not None:
            return f"CDF: {feature_name}"
        return "CDF"
