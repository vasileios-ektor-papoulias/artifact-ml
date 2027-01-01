from collections.abc import Hashable, Mapping

from matplotlib.figure import Figure

from artifact_core._libs.artifacts.regression.scatter.calculator import RegressionScatterCalculator
from artifact_core._libs.artifacts.regression.scatter.drawer import (
    ScatterConfig,
    ScatterDrawer,
    ScatterLabels,
)
from artifact_core._libs.artifacts.regression.scatter.qq_calculator import ResidualQQCalculator


class RegressionScatterPlotter:
    @staticmethod
    def plot_predicted_vs_true(
        true: Mapping[Hashable, float],
        predicted: Mapping[Hashable, float],
        target_name: str,
        config: ScatterConfig = ScatterConfig(),
    ) -> Figure:
        arr_points = RegressionScatterCalculator.compute_predicted_vs_true(
            true=true, predicted=predicted
        )
        start = float(arr_points.min())
        return ScatterDrawer.draw(
            arr_points=arr_points,
            labels=ScatterLabels(
                title="Predicted vs True Values",
                x_axis=f"True {target_name}",
                y_axis=f"Predicted {target_name}",
                reference="Perfect prediction",
            ),
            reference_start=(start, start),
            reference_slope=1.0,
            config=config,
        )

    @staticmethod
    def plot_residuals_vs_predicted(
        true: Mapping[Hashable, float],
        predicted: Mapping[Hashable, float],
        target_name: str,
        config: ScatterConfig = ScatterConfig(),
    ) -> Figure:
        arr_points = RegressionScatterCalculator.compute_residuals_vs_predicted(
            true=true, predicted=predicted
        )
        return ScatterDrawer.draw(
            arr_points=arr_points,
            labels=ScatterLabels(
                title="Residuals vs Predicted Values",
                x_axis=f"Predicted {target_name}",
                y_axis="Residual (true minus predicted)",
                reference="Perfect prediction",
            ),
            reference_start=(float(arr_points[0, 0]), 0.0),
            reference_slope=0.0,
            config=config,
        )

    @staticmethod
    def plot_residual_qq(
        true: Mapping[Hashable, float],
        predicted: Mapping[Hashable, float],
        config: ScatterConfig = ScatterConfig(),
    ) -> Figure:
        arr_points = ResidualQQCalculator.compute(true=true, predicted=predicted)
        normal_line = ResidualQQCalculator.compute_normal_line(true=true, predicted=predicted)
        return ScatterDrawer.draw(
            arr_points=arr_points,
            labels=ScatterLabels(
                title="Normal Quantile Plot of the Residuals",
                x_axis="Quantile of the standard normal distribution",
                y_axis="Residual (true minus predicted)",
                reference="Normal distribution with the same mean and deviation",
            ),
            reference_start=(0.0, normal_line.mean),
            reference_slope=normal_line.std,
            config=config,
        )
