import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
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
from artifact_core.regression._resources import RegressionArtifactResources


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (MAEScore, 1),
        (MSEScore, 1.5),
        (RMSEScore, 1.5**0.5),
        (MedianAbsoluteErrorScore, 1),
        (MaxErrorScore, 2),
        (MeanErrorScore, -0.5),
        (R2Score, 0.4),
        (ExplainedVarianceScore, 0.5),
        (MAPEScore, 0.4125),
        (PearsonCorrelationScore, 11 / 170**0.5),
        (SpearmanCorrelationScore, 4.5 / 22.5**0.5),
    ],
)
def test_compute(
    resource_spec: TargetSpecProtocol,
    resources: RegressionArtifactResources,
    artifact_class: type[RegressionScore[NoArtifactHyperparams]],
    expected: float,
) -> None:
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NoArtifactHyperparams())
    assert artifact.compute(resources=resources) == pytest.approx(expected)
