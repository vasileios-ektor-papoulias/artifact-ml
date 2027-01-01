from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array

LegendLocation = Literal["best", "lower left", "lower right", "upper right"]
Point = tuple[float, float]


@dataclass(frozen=True)
class CurveConfig:
    dpi: int = 120
    figsize: tuple[float, float] = (6.0, 4.5)
    linewidth: float = 2.0
    alpha: float = 1.0
    color: str = "blue"
    show_baseline: bool = True
    linestyle_baseline: str = "--"
    linewidth_baseline: float = 1.0
    alpha_baseline: float = 1.0
    color_baseline: str = "black"


@dataclass(frozen=True)
class CurveLabels:
    curve: str
    title: str
    x_axis: str
    y_axis: str
    legend_location: LegendLocation


class CurveDrawer:
    @classmethod
    def draw_with_diagonal(
        cls,
        arr_points: Array,
        labels: CurveLabels,
        config: CurveConfig,
        diagonal: tuple[Point, Point],
    ) -> Figure:
        fig, ax = cls._draw_curve(arr_points=arr_points, labels=labels, config=config)
        if config.show_baseline:
            (x_start, y_start), (x_end, y_end) = diagonal
            ax.plot(
                [x_start, x_end],
                [y_start, y_end],
                linestyle=config.linestyle_baseline,
                color=config.color_baseline,
                lw=config.linewidth_baseline,
                alpha=config.alpha_baseline,
                label="Baseline",
            )
        return cls._finish(fig=fig, ax=ax, labels=labels)

    @classmethod
    def draw_with_level(
        cls, arr_points: Array, labels: CurveLabels, config: CurveConfig, level: float
    ) -> Figure:
        fig, ax = cls._draw_curve(arr_points=arr_points, labels=labels, config=config)
        if config.show_baseline:
            ax.hlines(
                y=level,
                xmin=0,
                xmax=1,
                linestyle=config.linestyle_baseline,
                colors=config.color_baseline,
                lw=config.linewidth_baseline,
                alpha=config.alpha_baseline,
                label=f"Baseline (π={level:.2f})",
            )
        return cls._finish(fig=fig, ax=ax, labels=labels)

    @staticmethod
    def draw_note(note: str, config: CurveConfig) -> Figure:
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.text(
            x=0.5,
            y=0.5,
            s=note,
            ha="center",
            va="center",
            fontsize=11,
            alpha=0.8,
            wrap=True,
            parse_math=False,
        )
        ax.axis("off")
        fig.tight_layout()
        plt.close(fig)
        return fig

    @staticmethod
    def _draw_curve(
        arr_points: Array, labels: CurveLabels, config: CurveConfig
    ) -> tuple[Figure, Axes]:
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.plot(
            arr_points[:, 0],
            arr_points[:, 1],
            lw=config.linewidth,
            color=config.color,
            alpha=config.alpha,
            label=labels.curve,
        )
        return fig, ax

    @staticmethod
    def _finish(fig: Figure, ax: Axes, labels: CurveLabels) -> Figure:
        ax.set_title(label=labels.title, wrap=True, parse_math=False)
        ax.set_xlabel(xlabel=labels.x_axis)
        ax.set_ylabel(ylabel=labels.y_axis)
        ax.grid(visible=True, linestyle="--", linewidth=0.7, alpha=0.6)
        ax.set_xlim(left=0.0, right=1.0)
        ax.set_ylim(bottom=0.0, top=1.05)
        ax.legend(loc=labels.legend_location)
        fig.tight_layout()
        plt.close(fig)
        return fig
