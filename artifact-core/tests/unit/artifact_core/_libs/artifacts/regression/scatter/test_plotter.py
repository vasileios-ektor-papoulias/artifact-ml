from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._libs.artifacts.regression.scatter.calculator import RegressionScatterCalculator
from artifact_core._libs.artifacts.regression.scatter.drawer import ScatterDrawer
from artifact_core._libs.artifacts.regression.scatter.plotter import RegressionScatterPlotter
from artifact_core._libs.artifacts.regression.scatter.qq_calculator import ResidualQQCalculator
from pytest_mock import MockerFixture


def test_plot_predicted_vs_true(
    mocker: MockerFixture, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    draw = mocker.patch.object(target=ScatterDrawer, attribute="draw")
    fig = RegressionScatterPlotter.plot_predicted_vs_true(
        true=true, predicted=predicted, target_name="MaxHR"
    )
    assert fig is draw.return_value
    arguments = draw.call_args.kwargs
    np.testing.assert_array_equal(
        arguments["arr_points"],
        RegressionScatterCalculator.compute_predicted_vs_true(true=true, predicted=predicted),
    )
    assert (arguments["labels"].x_axis, arguments["labels"].y_axis) == (
        "True MaxHR",
        "Predicted MaxHR",
    )
    assert (arguments["reference_start"], arguments["reference_slope"]) == ((1, 1), 1)


def test_plot_residuals_vs_predicted(
    mocker: MockerFixture, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    draw = mocker.patch.object(target=ScatterDrawer, attribute="draw")
    fig = RegressionScatterPlotter.plot_residuals_vs_predicted(
        true=true, predicted=predicted, target_name="MaxHR"
    )
    assert fig is draw.return_value
    arguments = draw.call_args.kwargs
    np.testing.assert_array_equal(
        arguments["arr_points"],
        RegressionScatterCalculator.compute_residuals_vs_predicted(true=true, predicted=predicted),
    )
    assert arguments["labels"].x_axis == "Predicted MaxHR"
    assert (arguments["reference_start"], arguments["reference_slope"]) == ((2, 0), 0)


def test_plot_residual_qq(
    mocker: MockerFixture, true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    draw = mocker.patch.object(target=ScatterDrawer, attribute="draw")
    fig = RegressionScatterPlotter.plot_residual_qq(true=true, predicted=predicted)
    assert fig is draw.return_value
    arguments = draw.call_args.kwargs
    np.testing.assert_array_equal(
        arguments["arr_points"], ResidualQQCalculator.compute(true=true, predicted=predicted)
    )
    assert arguments["reference_start"] == (0, -0.5)
    assert arguments["reference_slope"] == pytest.approx(1.25**0.5)
