from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombinationConfig, PlotCombiner


@dataclass(frozen=True)
class ProjectionPlotterConfig:
    scatter_color: str = "olive"
    failed_suffix: str = "Projection failed (rank or numeric issues)."
    figsize: tuple[int, int] = (6, 6)
    title_prefix: str = "2D Projection"
    combined_config: PlotCombinationConfig = PlotCombinationConfig(
        n_cols=2,
        dpi=150,
        figsize_horizontal_multiplier=4,
        figsize_vertical_multiplier=4,
        tight_layout_rect=(0, 0, 1, 0.95),
        tight_layout_pad=0.1,
        subplots_adjust_hspace=0.1,
        subplots_adjust_wspace=0.1,
        fig_title_fontsize=10,
        include_fig_titles=True,
        combined_title="2D Projection Comparison",
        combined_title_vertical_position=1.1,
    )
    combined_plot_real_key: str = "Real"
    combined_plot_synthetic_key: str = "Synthetic"


class ProjectionPlotter:
    def __init__(self, config: ProjectionPlotterConfig | None = None):
        if config is None:
            config = ProjectionPlotterConfig()
        self._config = config

    def produce_projection_comparison_plot(
        self,
        arr_juxtaposition: Array,
        projection_name: str,
    ) -> Figure:
        fig_real, fig_synth = (
            self.produce_projection_plot(
                dataset_projection_2d=self._select_series(
                    arr_juxtaposition=arr_juxtaposition, series=series
                ),
                projection_name=projection_name,
            )
            for series in (0, 1)
        )
        if len(arr_juxtaposition) > 0:
            self._share_limits(axes=[fig_real.axes[0], fig_synth.axes[0]])
        dict_plots = {
            self._config.combined_plot_real_key: fig_real,
            self._config.combined_plot_synthetic_key: fig_synth,
        }
        combined_fig = PlotCombiner.combine(plots=dict_plots, config=self._config.combined_config)
        general_title = self._config.combined_config.combined_title
        combined_fig.suptitle(
            t=f"{general_title}: {projection_name}",
            y=self._config.combined_config.combined_title_vertical_position,
        )
        return combined_fig

    def produce_projection_plot(
        self, dataset_projection_2d: Array | None, projection_name: str
    ) -> Figure:
        self._validate_projection(dataset_projection=dataset_projection_2d)
        fig, ax = plt.subplots(figsize=self._config.figsize)
        plt.close(fig=fig)
        if dataset_projection_2d is None:
            ax.set_title(label=f"{projection_name}: {self._config.failed_suffix}")
            ax.axis("off")
        else:
            sns.scatterplot(
                x=dataset_projection_2d[:, 0],
                y=dataset_projection_2d[:, 1],
                color=self._config.scatter_color,
                ax=ax,
            )
            ax.set_xlabel("Dim 1")
            ax.set_ylabel("Dim 2")
            fig.suptitle(f"{self._config.title_prefix}: {projection_name}")
        return fig

    @staticmethod
    def _select_series(arr_juxtaposition: Array, series: int) -> Array | None:
        if len(arr_juxtaposition) == 0:
            return None
        return arr_juxtaposition[arr_juxtaposition[:, 2] == series, :2]

    @staticmethod
    def _share_limits(axes: Sequence[Axes]):
        x_limits = np.array([ax.get_xlim() for ax in axes])
        y_limits = np.array([ax.get_ylim() for ax in axes])
        for ax in axes:
            ax.set_xlim(x_limits.min(), x_limits.max())
            ax.set_ylim(y_limits.min(), y_limits.max())

    @staticmethod
    def _validate_projection(dataset_projection: Array | None):
        if dataset_projection is not None:
            if dataset_projection.ndim != 2 or dataset_projection.shape[1] != 2:
                raise ValueError(f"Expected shape: (n_samples, 2), got {dataset_projection.shape}.")
