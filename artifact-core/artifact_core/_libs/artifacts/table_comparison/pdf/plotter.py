from collections.abc import Mapping, Sequence

import pandas as pd
from matplotlib.figure import Figure

from artifact_core._libs.artifacts.table_comparison.pdf.calculator import TabularPDFCalculator
from artifact_core._libs.tools.plotters.pdf_plotter import PDFConfig, PDFPlotter
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombinationConfig, PlotCombiner
from artifact_core._libs.tools.plotters.pmf_plotter import PMFConfig, PMFPlotter


class TabularPDFPlotter:
    _pmf_config = PMFConfig(plot_color="olive", alpha=0.7, axis_font_size="14", rotation="vertical")
    _pdf_config = PDFConfig(
        plot_color="olive",
        gridline_color="black",
        gridline_style=":",
        axis_font_size="14",
        minor_ax_grid_linewidth=0.1,
        major_ax_grid_linewidth=1.0,
        cts_density_enable_kde=True,
        cts_densitiy_alpha=0.7,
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
        combined_title="Probability Density Functions",
        combined_title_vertical_position=1.0,
    )

    @classmethod
    def get_pdf_plot(
        cls,
        dataset: pd.DataFrame,
        features_order: Sequence[str],
        cts_features: Sequence[str],
        cat_features: Sequence[str],
        cat_unique_map: Mapping[str, Sequence[str]],
    ) -> Figure:
        plots = cls.get_pdf_plot_collection(
            dataset=dataset,
            features_order=features_order,
            cts_features=cts_features,
            cat_features=cat_features,
            cat_unique_map=cat_unique_map,
        )
        combined_plot = PlotCombiner.combine(plots=plots, config=cls._plot_combiner_config)
        return combined_plot

    @classmethod
    def get_pdf_plot_collection(
        cls,
        dataset: pd.DataFrame,
        features_order: Sequence[str],
        cts_features: Sequence[str],
        cat_features: Sequence[str],
        cat_unique_map: Mapping[str, Sequence[str]],
    ) -> Mapping[str, Figure]:
        feature_to_array = TabularPDFCalculator.compute_collection(
            seq_datasets=[dataset],
            features_order=features_order,
            cts_features=cts_features,
            cat_features=cat_features,
            cat_unique_map=cat_unique_map,
        )
        feature_to_curves = TabularPDFCalculator.compute_curves(
            seq_datasets=[dataset], cts_features=cts_features
        )
        return {
            feature: PMFPlotter.plot_pmf(
                arr_pmf=array,
                unique_categories=cat_unique_map.get(feature, []),
                feature_name=feature,
                config=cls._pmf_config,
            )
            if feature in cat_features
            else PDFPlotter.plot_arr_pdf(
                arr_pdf=array,
                arr_curves=feature_to_curves[feature],
                feature_name=feature,
                config=cls._pdf_config,
            )
            for feature, array in feature_to_array.items()
        }
