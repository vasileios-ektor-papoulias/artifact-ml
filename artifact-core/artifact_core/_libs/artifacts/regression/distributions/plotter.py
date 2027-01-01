from collections.abc import Hashable, Mapping

from matplotlib.figure import Figure

from artifact_core._libs.artifacts.regression.distributions.calculator import (
    RegressionDistributionCalculator,
)
from artifact_core._libs.tools.plotters.cdf_plotter import CDFPlotter
from artifact_core._libs.tools.plotters.overlaid_pdf_plotter import (
    OverlaidPDFConfig,
    OverlaidPDFPlotter,
)
from artifact_core._libs.tools.plotters.pdf_plotter import PDFPlotter


class RegressionDistributionPlotter:
    _target_pdf_config = OverlaidPDFConfig(label_a="True", label_b="Predicted")

    @staticmethod
    def plot_residual_pdf(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Figure:
        return PDFPlotter.plot_arr_pdf(
            arr_pdf=RegressionDistributionCalculator.compute_residual_pdf(
                true=true, predicted=predicted
            ),
            arr_curves=RegressionDistributionCalculator.compute_residual_curve(
                true=true, predicted=predicted
            ),
            feature_name="Residual (true minus predicted)",
        )

    @staticmethod
    def plot_absolute_error_cdf(
        true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
    ) -> Figure:
        arr_cdf = RegressionDistributionCalculator.compute_absolute_error_cdf(
            true=true, predicted=predicted
        )
        return CDFPlotter.plot_cdf(arr_cdf=arr_cdf, feature_name="Absolute error")

    @classmethod
    def plot_target_pdf(
        cls, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float], target_name: str
    ) -> Figure:
        return OverlaidPDFPlotter.plot_overlaid_pdf(
            arr_pdf=RegressionDistributionCalculator.compute_target_pdf(
                true=true, predicted=predicted
            ),
            arr_curves=RegressionDistributionCalculator.compute_target_curves(
                true=true, predicted=predicted
            ),
            feature_name=target_name,
            config=cls._target_pdf_config,
        )
