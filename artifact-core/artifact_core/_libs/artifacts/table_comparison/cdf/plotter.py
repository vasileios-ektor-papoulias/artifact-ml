from collections.abc import Sequence

import pandas as pd
from matplotlib.figure import Figure

from artifact_core._libs.artifacts.table_comparison.cdf.calculator import TabularCDFCalculator
from artifact_core._libs.tools.plotters.cdf_plotter import CDFConfig, CDFPlotter
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombinationConfig, PlotCombiner


class TabularCDFPlotter:
    _cdf_config = CDFConfig(
        plot_color="olive",
        plot_marker_size=5,
        plot_marker_edge_width=1,
        line_width=5,
        line_alpha=0.5,
        plot_marker="o",
        line_style="-",
        gridline_color="black",
        gridline_style=":",
        minor_ax_grid_linewidth=0.1,
        major_ax_grid_linewidth=1,
        axis_font_size="14",
    )
    _plot_combiner_config = PlotCombinationConfig(
        n_cols=3,
        dpi=150,
        figsize_horizontal_multiplier=6.0,
        figsize_vertical_multiplier=4.0,
        tight_layout_rect=(0, 0, 1, 0.95),
        tight_layout_pad=0.1,
        subplots_adjust_hspace=0.1,
        subplots_adjust_wspace=0.1,
        fig_title_fontsize=5.0,
        include_fig_titles=False,
        combined_title="Cumulative Density Functions",
        combined_title_vertical_position=1.0,
    )

    @classmethod
    def get_cdf_plot(
        cls,
        dataset: pd.DataFrame,
        cts_features: Sequence[str],
    ):
        plots = cls.get_cdf_plot_collection(
            dataset=dataset,
            cts_features=cts_features,
        )
        combined_plot = PlotCombiner.combine(plots=plots, config=cls._plot_combiner_config)
        return combined_plot

    @classmethod
    def get_cdf_plot_collection(
        cls,
        dataset: pd.DataFrame,
        cts_features: Sequence[str],
    ) -> dict[str, Figure]:
        feature_to_arr_cdf = TabularCDFCalculator.compute_collection(
            seq_datasets=[dataset], cts_features=cts_features
        )
        return {
            feature: CDFPlotter.plot_cdf(
                arr_cdf=arr_cdf, feature_name=feature, config=cls._cdf_config
            )
            for feature, arr_cdf in feature_to_arr_cdf.items()
        }
