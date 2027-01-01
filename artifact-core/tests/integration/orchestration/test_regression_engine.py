from math import nan
from typing import Any

import numpy as np
import pytest
from artifact_core.regression import (
    RegressionArrays,
    RegressionEngine,
    RegressionPlots,
    RegressionPlotType,
    RegressionScoreCollections,
    RegressionScores,
    RegressionScoreType,
    TargetSpec,
)
from artifact_core.regression.hyperparams import (
    AbsoluteErrorQuantilesHyperparams,
    TrueValueBinsHyperparams,
)
from artifact_core.spi.artifact import NoArtifactHyperparams

# Any, because mypy checks an unpacked dictionary against every parameter.
VALUES: dict[str, Any] = {
    "true": {0: 1.0, 1: 2.0, 2: 4.0, 3: 5.0},
    "predicted": {3: 7.0, 2: 3.0, 1: 2.0, 0: 2.0},
}


@pytest.fixture
def engine() -> RegressionEngine:
    return RegressionEngine.build(resource_spec=TargetSpec(target_name="MaxHR"))


@pytest.mark.parametrize(
    "hyperparams, expected",
    [
        (None, {"BIN_1": 1, "BIN_2": 0, "BIN_3": 1, "BIN_4": 2}),
        (TrueValueBinsHyperparams(n_bins=2), {"BIN_1": 0.5, "BIN_2": 1.5}),
    ],
)
def test_mae_by_true_value_bin(
    engine: RegressionEngine,
    hyperparams: TrueValueBinsHyperparams | None,
    expected: dict[str, float],
) -> None:
    scores = engine.produce_regression_score_collection(
        score_collection_type=RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN,
        **VALUES,
        hyperparams=hyperparams,
    )
    assert scores == pytest.approx(expected)


@pytest.mark.parametrize(
    "hyperparams, expected",
    [
        (None, {"0.5": 1, "0.75": 1.25, "0.9": 1.7, "0.95": 1.85, "0.99": 1.97}),
        (AbsoluteErrorQuantilesHyperparams(quantiles=[1.0]), {"1.0": 2}),
    ],
)
def test_absolute_error_quantiles(
    engine: RegressionEngine,
    hyperparams: AbsoluteErrorQuantilesHyperparams | None,
    expected: dict[str, float],
) -> None:
    scores = engine.produce_regression_score_collection(
        score_collection_type=RegressionScoreCollections.ABSOLUTE_ERROR_QUANTILES,
        **VALUES,
        hyperparams=hyperparams,
    )
    assert scores == pytest.approx(expected)


@pytest.mark.parametrize(
    "true, score_type, expected",
    [
        ({0: 3.0, 1: 3.0}, RegressionScores.R2, nan),
        ({0: 3.0, 1: 3.0}, RegressionScores.PEARSON_CORRELATION, nan),
        ({0: 3.0, 1: 3.0}, RegressionScores.MAPE, 1 / 2),
        ({0: 0.0, 1: 3.0}, RegressionScores.MAPE, nan),
        ({0: 0.0, 1: 3.0}, RegressionScores.PEARSON_CORRELATION, 1),
    ],
)
def test_constant_target_and_zero_true_value(
    engine: RegressionEngine,
    true: dict[int, float],
    score_type: RegressionScoreType[NoArtifactHyperparams],
    expected: float,
) -> None:
    score = engine.produce_regression_score(
        score_type=score_type, true=true, predicted={0: 2.0, 1: 5.0}
    )
    assert score == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize("plot_type", RegressionPlots.get_artifact_types(), ids=repr)
@pytest.mark.parametrize(
    "true, predicted",
    [
        ({0: 3.0, 1: 3.0}, {0: 2.0, 1: 5.0}),
        ({0: 3.0, 1: 4.0}, {0: 3.0, 1: 4.0}),
        ({0: 3.0}, {0: 2.0}),
    ],
    ids=["constant target", "no errors", "one item"],
)
def test_plots_of_unusual_values(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    engine: RegressionEngine,
    plot_type: RegressionPlotType[NoArtifactHyperparams],
    true: dict[int, float],
    predicted: dict[int, float],
) -> None:
    fig = engine.produce_regression_plot(plot_type=plot_type, true=true, predicted=predicted)
    assert len(fig.axes) == 1


def test_residual_is_true_minus_predicted(engine: RegressionEngine) -> None:
    # Any for the same reason as above.
    values: dict[str, Any] = {"true": {0: 5.0}, "predicted": {0: 3.0}}
    mean_error = engine.produce_regression_score(score_type=RegressionScores.MEAN_ERROR, **values)
    stats = engine.produce_regression_score_collection(
        score_collection_type=RegressionScoreCollections.RESIDUAL_STATS, **values
    )
    arr_residuals = engine.produce_regression_array(
        array_type=RegressionArrays.RESIDUALS_VS_PREDICTED, **values
    )
    arr_qq = engine.produce_regression_array(array_type=RegressionArrays.RESIDUAL_QQ, **values)
    assert (mean_error, stats["mean"]) == (2, 2)
    np.testing.assert_array_equal(arr_residuals, [[3, 2]])
    np.testing.assert_array_equal(arr_qq, [[0, 2]])
