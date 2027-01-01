from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)


@dataclass(frozen=True)
class ConfusionMatrixPlotConfig:
    title: str | None = "Confusion Matrix"
    dpi: int = 120
    show_values: bool = True
    value_fmt: str = ".2f"


class ConfusionMatrixPlotter:
    _figsize_two_classes = (5.0, 4.0)
    _size_per_further_class = 0.7
    _n_characters_that_fit = 10
    _size_per_further_character = 0.1

    @classmethod
    def plot(
        cls,
        arr_cm: Array,
        class_names: Sequence[str],
        normalization: ConfusionMatrixNormalizationStrategy,
        config: ConfusionMatrixPlotConfig = ConfusionMatrixPlotConfig(),
    ) -> Figure:
        fig, ax = plt.subplots(figsize=cls._get_figsize(class_names=class_names), dpi=config.dpi)
        image = cls._draw_matrix(ax=ax, arr_cm=arr_cm)
        cls._decorate_axes(ax=ax, title=config.title, class_names=class_names)
        fig.colorbar(mappable=image, ax=ax, fraction=0.046, pad=0.04)
        if config.show_values:
            cls._annotate_cells(
                ax=ax,
                arr_cm=arr_cm,
                is_count=normalization is ConfusionMatrixNormalizationStrategy.NONE,
                value_fmt=config.value_fmt,
            )
        cls._arrange(fig=fig, ax=ax)
        plt.close(fig)
        return fig

    @classmethod
    def _get_figsize(cls, class_names: Sequence[str]) -> tuple[float, float]:
        width, height = cls._figsize_two_classes
        n_further_classes = max(len(class_names) - 2, 0)
        n_further_characters = cls._count_further_characters(class_names=class_names)
        extra = (
            cls._size_per_further_class * n_further_classes
            + cls._size_per_further_character * n_further_characters
        )
        return width + extra, height + extra

    @classmethod
    def _count_further_characters(cls, class_names: Sequence[str]) -> int:
        return max(max(map(len, class_names)) - cls._n_characters_that_fit, 0)

    @staticmethod
    def _draw_matrix(ax: Axes, arr_cm: Array) -> AxesImage:
        # Right predictions, on the diagonal, are green, and wrong ones red.
        signed = arr_cm * (2 * np.eye(N=len(arr_cm)) - 1)
        max_abs = float(np.max(np.abs(signed))) or 1.0
        colormap = LinearSegmentedColormap.from_list(
            name="bad_to_good", colors=["red", "white", "green"], N=256
        )
        norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
        return ax.imshow(signed, cmap=colormap, norm=norm, interpolation="nearest")

    @classmethod
    def _decorate_axes(cls, ax: Axes, title: str | None, class_names: Sequence[str]) -> None:
        n_classes = len(class_names)
        ax.set_title(label=title or "")
        ax.set_xlabel(xlabel="Predicted label")
        ax.set_ylabel(ylabel="True label")
        ax.set_xticks(ticks=range(n_classes), labels=class_names, parse_math=False)
        ax.set_yticks(ticks=range(n_classes), labels=class_names, parse_math=False)
        if n_classes > 2 or cls._count_further_characters(class_names=class_names) > 0:
            for label in ax.get_xticklabels():
                label.set(rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xticks(ticks=np.arange(-0.5, n_classes, 1), minor=True)
        ax.set_yticks(ticks=np.arange(-0.5, n_classes, 1), minor=True)
        ax.grid(which="minor", color="w", linestyle="-", linewidth=2, alpha=0.5)
        ax.tick_params(axis="both", which="both", length=0)

    @staticmethod
    def _annotate_cells(ax: Axes, arr_cm: Array, is_count: bool, value_fmt: str) -> None:
        threshold = arr_cm.max() / 2.0
        for (idx_row, idx_column), value in np.ndenumerate(arr_cm):
            ax.text(
                x=idx_column,
                y=idx_row,
                s=f"{int(value)}" if is_count else format(value, value_fmt),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=10,
            )

    @staticmethod
    def _arrange(fig: Figure, ax: Axes) -> None:
        # Made square after the layout, the matrix only shrinks, so that its labels still fit.
        ax.set_aspect(aspect="auto")
        fig.tight_layout()
        ax.set_aspect(aspect="equal")
