from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker
from artifact_core._libs.tools.plotters.text_wrapper import TextWrapper


@dataclass(frozen=True)
class OverlaidPMFConfig:
    plot_color_a: str = "olive"
    plot_color_b: str = "crimson"
    axis_font_size: str = "14"
    label_a: str = "A"
    label_b: str = "B"
    cat_density_alpha_a: float = 0.8
    cat_density_alpha_b: float = 0.8
    cat_pmf_bar_width: float = 0.4
    rotation: str = "vertical"


class OverlaidPMFPlotter:
    _ylabel = "Probability"

    @classmethod
    def plot_overlaid_pmf(
        cls,
        arr_pmf: Array,
        unique_categories: Sequence[str],
        feature_name: str | None = None,
        config: OverlaidPMFConfig = OverlaidPMFConfig(),
    ) -> Figure:
        title = cls._get_title(feature_name=feature_name)
        xlabel = cls._get_xlabel(feature_name=feature_name)
        bar_width = config.cat_pmf_bar_width
        bar_centerpoints, shares_a = ArrayStacker.select(arr_stacked=arr_pmf, number=0).T
        _, shares_b = ArrayStacker.select(arr_stacked=arr_pmf, number=1).T
        fig, ax = plt.subplots()
        plt.close(fig)
        ax.bar(
            x=bar_centerpoints - bar_width / 2,
            height=shares_a,
            width=bar_width,
            color=config.plot_color_a,
            alpha=config.cat_density_alpha_a,
            label=config.label_a,
        )
        ax.bar(
            x=bar_centerpoints + bar_width / 2,
            height=shares_b,
            width=bar_width,
            color=config.plot_color_b,
            alpha=config.cat_density_alpha_b,
            label=config.label_b,
        )
        ax.set_xticks(ticks=bar_centerpoints)
        # The names of a feature and its categories can hold a "$", which would start a formula.
        ax.set_xticklabels(labels=unique_categories, rotation=config.rotation, parse_math=False)
        ax.set_xlabel(
            xlabel=TextWrapper.wrap(text=xlabel), fontsize=config.axis_font_size, parse_math=False
        )
        ax.set_ylabel(ylabel=cls._ylabel, fontsize=config.axis_font_size)
        ax.legend()
        fig.suptitle(t=TextWrapper.wrap(text=title), parse_math=False)
        return fig

    @staticmethod
    def _get_title(feature_name: str | None = None) -> str:
        if feature_name is not None:
            return f"PMF Comparison: {feature_name}"
        return "PMF Comparison"

    @staticmethod
    def _get_xlabel(feature_name: str | None = None) -> str:
        if feature_name is not None:
            return feature_name
        return "Categories"
