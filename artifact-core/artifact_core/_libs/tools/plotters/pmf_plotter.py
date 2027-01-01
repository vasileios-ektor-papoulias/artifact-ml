from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.calculators.array_stacker import ArrayStacker


@dataclass(frozen=True)
class PMFConfig:
    plot_color: str = "olive"
    alpha: float = 0.7
    axis_font_size: str = "14"
    rotation: str = "vertical"


class PMFPlotter:
    _ylabel = "Probability"

    @classmethod
    def plot_pmf(
        cls,
        arr_pmf: Array,
        unique_categories: Sequence[str],
        feature_name: str | None = None,
        config: PMFConfig = PMFConfig(),
    ) -> Figure:
        title = cls._get_title(feature_name=feature_name)
        xlabel = cls._get_xlabel(feature_name=feature_name)
        bar_centerpoints, shares = ArrayStacker.select(arr_stacked=arr_pmf, number=0).T
        fig, ax = plt.subplots()
        plt.close(fig)
        ax.bar(
            x=bar_centerpoints,
            height=shares,
            color=config.plot_color,
            alpha=config.alpha,
        )
        ax.set_xticks(ticks=bar_centerpoints)
        ax.set_xticklabels(labels=unique_categories, rotation=config.rotation)
        ax.set_xlabel(xlabel=xlabel, fontsize=config.axis_font_size)
        ax.set_ylabel(ylabel=cls._ylabel, fontsize=config.axis_font_size)
        fig.suptitle(t=title)
        return fig

    @staticmethod
    def _get_title(feature_name: str | None = None) -> str:
        if feature_name is not None:
            return f"PMF: {feature_name}"
        return "PMF"

    @staticmethod
    def _get_xlabel(feature_name: str | None = None) -> str:
        if feature_name is not None:
            return feature_name
        return "Categories"
