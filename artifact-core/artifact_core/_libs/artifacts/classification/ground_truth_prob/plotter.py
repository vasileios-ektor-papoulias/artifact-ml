from artifact_core._libs.artifacts.classification.ground_truth_prob.pdf_calculator import (
    GroundTruthProbPDFCalculator,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.tools.plotters.pdf_plotter import PDFConfig, PDFPlotter
from matplotlib.figure import Figure


class GroundTruthProbPDFPlotter:
    _prob_col_name: str = "P(y=ground_truth)"
    _pdf_config = PDFConfig(
        plot_color="green",
        gridline_color="grey",
        gridline_style="--",
        axis_font_size="12",
        minor_ax_grid_linewidth=0.2,
        major_ax_grid_linewidth=0.8,
        cts_density_enable_kde=True,
        cts_densitiy_alpha=0.6,
    )

    @classmethod
    def plot(
        cls,
        classification_results: ClassificationResults[ClassSpecProtocol],
        true_class_store: ClassStore[ClassSpecProtocol],
    ) -> Figure:
        arr_pdf = GroundTruthProbPDFCalculator.compute(
            classification_results=classification_results, true_class_store=true_class_store
        )
        arr_curve = GroundTruthProbPDFCalculator.compute_curve(
            classification_results=classification_results, true_class_store=true_class_store
        )
        return PDFPlotter.plot_arr_pdf(
            arr_pdf=arr_pdf,
            arr_curves=arr_curve,
            feature_name=cls._prob_col_name,
            config=cls._pdf_config,
        )
