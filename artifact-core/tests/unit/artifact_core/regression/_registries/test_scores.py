from typing import Any

import pytest
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.base import RegressionScore
from artifact_core.regression._artifacts.scores.metrics import (
    ExplainedVarianceScore,
    MAEScore,
    MAPEScore,
    MaxErrorScore,
    MeanErrorScore,
    MedianAbsoluteErrorScore,
    MSEScore,
    PearsonCorrelationScore,
    R2Score,
    RMSEScore,
    SpearmanCorrelationScore,
)
from artifact_core.regression._registries.scores import RegressionScoreRegistry
from artifact_core.regression._types.scores import (
    RegressionScores,
    RegressionScoreType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (RegressionScores.MAE, MAEScore),
        (RegressionScores.MSE, MSEScore),
        (RegressionScores.RMSE, RMSEScore),
        (RegressionScores.MEDIAN_ABSOLUTE_ERROR, MedianAbsoluteErrorScore),
        (RegressionScores.MAX_ERROR, MaxErrorScore),
        (RegressionScores.MEAN_ERROR, MeanErrorScore),
        (RegressionScores.R2, R2Score),
        (RegressionScores.EXPLAINED_VARIANCE, ExplainedVarianceScore),
        (RegressionScores.MAPE, MAPEScore),
        (RegressionScores.PEARSON_CORRELATION, PearsonCorrelationScore),
        (RegressionScores.SPEARMAN_CORRELATION, SpearmanCorrelationScore),
    ],
)
def test_get(
    resource_spec: TargetSpecProtocol,
    artifact_type: RegressionScoreType[Any],
    artifact_class: type[RegressionScore],
) -> None:
    artifact = RegressionScoreRegistry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
