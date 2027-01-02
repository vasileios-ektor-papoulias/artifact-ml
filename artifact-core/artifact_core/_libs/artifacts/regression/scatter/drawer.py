from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.plotters.text_wrapper import TextWrapper

Point = tuple[float, float]


@dataclass(frozen=True)
class ScatterConfig:
    dpi: int = 120
    figsize: tuple[float, float] = (6.0, 4.5)
    color: str = "olive"
    marker_size: float = 20.0
    alpha: float = 0.6
    color_reference: str = "black"
    linestyle_reference: str = "--"
    linewidth_reference: float = 1.0


@dataclass(frozen=True)
class ScatterLabels:
    title: str
    x_axis: str
    y_axis: str
    reference: str


class ScatterDrawer:
    @staticmethod
    def draw(
        arr_points: Array,
        labels: ScatterLabels,
        reference_start: Point,
        reference_slope: float,
        config: ScatterConfig,
    ) -> Figure:
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        x_values, y_values = arr_points.T
        ax.scatter(
            x=x_values, y=y_values, s=config.marker_size, color=config.color, alpha=config.alpha
        )
        ax.axline(
            xy1=reference_start,
            slope=reference_slope,
            color=config.color_reference,
            linestyle=config.linestyle_reference,
            linewidth=config.linewidth_reference,
            label=labels.reference,
        )
        ax.set_title(label=labels.title)
        # The name of the target can hold a "$", which would start a formula.
        ax.set_xlabel(xlabel=TextWrapper.wrap(text=labels.x_axis), parse_math=False)
        ax.set_ylabel(ylabel=TextWrapper.wrap(text=labels.y_axis), parse_math=False)
        ax.grid(visible=True, linestyle="--", linewidth=0.7, alpha=0.6)
        ax.set_axisbelow(b=True)
        ax.legend()
        fig.tight_layout()
        plt.close(fig)
        return fig
