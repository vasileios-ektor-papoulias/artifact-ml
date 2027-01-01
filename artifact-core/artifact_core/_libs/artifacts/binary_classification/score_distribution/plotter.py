from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass

from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.pdf_calculator import (
    ScorePDFCalculator,
)
from artifact_core._libs.tools.plotters.overlaid_pdf_plotter import (
    OverlaidPDFConfig,
    OverlaidPDFPlotter,
)
from artifact_core._libs.tools.plotters.pdf_plotter import PDFConfig, PDFPlotter


@dataclass(frozen=True)
class ScoreDistributionPlotterConfig:
    prob_col_name: str = "P(y=positive)"
    single_title_prefix: str | None = None
    label_positive: str = "Positive (true)"
    label_negative: str = "Negative (true)"
    label_all: str = "All"


class ScorePDFPlotter:
    _pdf_config = PDFConfig(
        plot_color="blue",
        gridline_color="grey",
        gridline_style="--",
        axis_font_size="12",
        minor_ax_grid_linewidth=0.2,
        major_ax_grid_linewidth=0.8,
        cts_density_enable_kde=True,
        cts_densitiy_alpha=0.6,
    )
    _overlaid_pdf_config = OverlaidPDFConfig(
        label_a="Positive (true)",
        label_b="Negative (true)",
        plot_color_a="green",
        plot_color_b="red",
        cts_densitiy_alpha_a=0.8,
        cts_densitiy_alpha_b=0.5,
    )

    @classmethod
    def plot(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        split: BinarySampleSplit,
        config: ScoreDistributionPlotterConfig = ScoreDistributionPlotterConfig(),
    ) -> Figure:
        arr_pdf = ScorePDFCalculator.compute(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, split=split
        )
        return cls._plot_arr_pdf(arr_pdf=arr_pdf, split=split, config=config)

    @classmethod
    def plot_multiple(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        splits: Iterable[BinarySampleSplit],
        config: ScoreDistributionPlotterConfig = ScoreDistributionPlotterConfig(),
    ) -> dict[BinarySampleSplit, Figure]:
        split_to_arr_pdf = ScorePDFCalculator.compute_multiple(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos, splits=list(splits)
        )
        return {
            split: cls._plot_arr_pdf(arr_pdf=arr_pdf, split=split, config=config)
            for split, arr_pdf in split_to_arr_pdf.items()
        }

    @classmethod
    def plot_overlaid(
        cls,
        id_to_is_pos: Mapping[Hashable, bool],
        id_to_prob_pos: Mapping[Hashable, float],
        config: ScoreDistributionPlotterConfig = ScoreDistributionPlotterConfig(),
    ) -> Figure:
        arr_pdf = ScorePDFCalculator.compute_overlaid(
            id_to_is_pos=id_to_is_pos, id_to_prob_pos=id_to_prob_pos
        )
        fig = OverlaidPDFPlotter.plot_overlaid_pdf(
            arr_pdf=arr_pdf,
            feature_name=config.prob_col_name,
            config=cls._overlaid_pdf_config,
        )
        return fig

    @classmethod
    def _plot_arr_pdf(
        cls, arr_pdf: Array, split: BinarySampleSplit, config: ScoreDistributionPlotterConfig
    ) -> Figure:
        return PDFPlotter.plot_arr_pdf(
            arr_pdf=arr_pdf,
            feature_name=cls._get_col_name(config=config, split=split),
            config=cls._pdf_config,
        )

    @staticmethod
    def _get_col_name(config: ScoreDistributionPlotterConfig, split: BinarySampleSplit) -> str:
        prefix = (config.single_title_prefix + ": ") if config.single_title_prefix else ""
        if split is BinarySampleSplit.ALL:
            suffix = config.label_all
        elif split is BinarySampleSplit.POSITIVE:
            suffix = config.label_positive
        elif split is BinarySampleSplit.NEGATIVE:
            suffix = config.label_negative
        return f"{prefix}{config.prob_col_name} — {suffix}"
